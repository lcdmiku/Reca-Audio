"""Add the unchanged ep3 control to a frozen restoration-stream evaluation."""

from collections import Counter
import json
from pathlib import Path
from statistics import fmean
import sys

from analyze_removal_rubrics import analyze
from paired_metrics import check_coverage, index, paired_summary
from report_restoration_streams_evaluation import ARMS, heldout, read, write
from run_base_stage import file_sha, jsonl


BASE = "base"
ALL = (BASE, *ARMS)


def versus_base(cohort, per_sample, metrics, jointly_generated=False):
    scores, differences = {}, {}
    for name, metric in metrics.items():
        scores[name] = {arm: fmean(per_sample[arm][row["id"]][metric] for row in cohort) for arm in ALL}
        differences[name] = {}
        for arm in ARMS:
            selected = [row for row in cohort if not jointly_generated or
                        all(per_sample[k][row["id"]]["generated"] for k in (BASE, arm))]
            differences[name][arm] = paired_summary(selected, *[[per_sample[k][row["id"]] for row in selected]
                                                               for k in (BASE, arm)], metric) if selected else None
    return dict(samples=len(cohort), means=scores, versus_base=differences)


def tta(old, current, out):
    frozen, manifest = old / "tta/common_manifest.jsonl", current / "tta/common_manifest.jsonl"
    if file_sha(frozen) != file_sha(manifest):
        raise ValueError("Base and post-training T2A manifests differ")
    cohort = jsonl(manifest)
    expected = index(cohort, "T2A manifest")
    controls = index(jsonl(frozen.parent / "base/ar.jsonl"), "Base AR")
    raw, scores = {}, {}
    for arm in ALL:
        folder = (frozen.parent if arm == BASE else manifest.parent) / arm
        raw[arm] = read(folder / "metrics.json")
        scores[arm] = index(raw[arm]["per_item"], arm)
        check_coverage(expected, scores[arm], arm)
        ar = index(jsonl(folder / "ar.jsonl"), f"{arm} AR")
        check_coverage(controls, ar, arm)
        for sample, item in scores[arm].items():
            if any(ar[sample][field] != controls[sample][field] for field in ("seed", "prefix_sha256")):
                raise ValueError(f"T2A input mismatch for {arm}/{sample}")
            ref = scores[BASE][sample]
            if any(item[field] != ref[field] for field in ("caption", "reference", "evaluated_frames", "clap_crop_seed")):
                raise ValueError(f"T2A scorer reference mismatch for {arm}/{sample}")
        for field in ("clap_checkpoint_sha256", "passt_checkpoint_sha256", "passt_source_sha256", "checkpoint_sha256"):
            if raw[arm]["means"][field] != raw[BASE]["means"][field]:
                raise ValueError(f"T2A scoring asset mismatch for {arm}/{field}")
    result = versus_base(cohort, scores, dict(CLAP="clap_nonfusion", KL="kl_passt_stable_audio"))
    result["fd_cnn14"] = {arm: raw[arm]["means"]["fd_cnn14"] for arm in ALL}
    result["scorer_receipt"] = raw[BASE]["means"]
    write(out / "tta_vs_base.json", result)


def edit(size, history, current, base_root, base_judge, out):
    manifest = current / "data" / f"edit{size}" / "editor.jsonl"
    cohort = jsonl(manifest)
    expected = index(cohort, "MMAE manifest")
    rubric_file = manifest.with_name("judge_meta.json")
    meta = index(read(rubric_file), "MMAE rubrics")
    check_coverage(expected, meta, "MMAE rubrics")
    if size == 20:
        base_manifest = index(jsonl(base_root / "data/editor.jsonl"), "historical Base MMAE")
        check_coverage(expected, base_manifest, "historical Base MMAE")
        for sample, row in expected.items():
            if any(value != base_manifest[sample][key] for key, value in row.items() if key != "audio"):
                raise ValueError(f"Historical Base uses a different MMAE input for {sample}")
    per_sample, official, media = {}, {}, {}
    for arm in ALL:
        prior = arm in ARMS[:2]
        folder = base_root if arm == BASE else history if prior else current / f"edit{size}"
        judge = folder / (base_judge if arm == BASE else "judge")
        mode = "source_instruction" if arm == BASE else arm
        summary = read(judge / "summary.json")
        official[arm] = summary["arms"][mode]
        if summary["config"]["metadata_sha256"] != file_sha(rubric_file):
            raise ValueError(f"Rubric manifest mismatch for {arm}")
        config = {key: summary["config"][key] for key in ("batch", "concurrency", "judge_seed", "temperature",
                                                         "top_k_disabled", "top_p", "max_new_tokens", "max_rubric_attempts")}
        checkpoint = {key: summary["judge"][key] for key in ("checkpoint_hashfile", "dtype", "checkpoint_revision",
                                                            "backend", "tokenizer_padding_side")}
        if arm == BASE:
            base_scorer = config, checkpoint
        elif (config, checkpoint) != base_scorer:
            raise ValueError(f"Judge configuration mismatch for {arm}")
        media[arm] = index(read(folder / "predictions" / f"{mode}_media.json"), f"{arm} media")
        per_sample[arm] = index([dict(row, id=row["sample_id"], generated=int(row["has_prediction"]))
                                 for row in read(judge / mode / "per_sample.json")], arm)
        check_coverage(expected, media[arm], f"{arm} media")
        check_coverage(expected, per_sample[arm], arm)
        raw = jsonl(judge / mode / "results.jsonl")
        wanted = {(r["id"], f"R{i}") for r in meta.values() for i in range(1, len(r["rubrics"]) + 1)}
        if {(row["sample_id"], row["rubric_id"]) for row in raw} != wanted or len(raw) != len(wanted):
            raise ValueError(f"Incomplete rubric coverage for {arm}")
        votes = Counter(row["sample_id"] for row in raw if len(row["scores"]) == 3)
        for sample, row in media[arm].items():
            valid = row["status"] == "ok"
            if valid != bool(per_sample[arm][sample]["generated"]) or votes[sample] != (len(meta[sample]["rubrics"]) if valid else 0):
                raise ValueError(f"Prediction and score disagree for {arm}/{sample}")
            ref, candidate = media[BASE][sample]["editor"], row["editor"]
            if any(ref[field] != candidate[field] for field in ("seed", "prefix_sha256", "reconstruction_frame_cap")
                   if field in ref and field in candidate):
                raise ValueError(f"Edit inputs differ for {arm}/{sample}")
    groups = {"all": cohort, "addition": [], "removal": [], "other": []}
    for row in cohort:
        ops = [op["operation"] for op in meta[row["id"]]["operations"]]
        groups[ops[0] if ops in (["addition"], ["removal"]) else "other"].append(row)
    fields = dict(IFR="instruction_following", CR="consistency", EMR="exact_match")
    output = {group: {"official": versus_base(rows, per_sample, dict(fields, Coverage="generated")),
                      "jointly_generated": versus_base(rows, per_sample, fields, jointly_generated=True)["versus_base"]}
              for group, rows in groups.items() if rows}
    write(out / f"edit{size}_vs_base.json", dict(official=official, strata=output, metadata_sha256=file_sha(rubric_file)))


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    if stage == "tta":
        tta(*map(Path, args))
    elif stage == "edit":
        size, old, current, base, judge, out = args
        edit(int(size), Path(old), Path(current), Path(base), judge, Path(out))
    elif stage == "heldout":
        heldout(*map(Path, args), arms=ALL, compare_arms=ALL)
    elif stage == "remove":
        folder, out = map(Path, args)
        write(out / "remove_vs_base.json", analyze(folder, ("Base", "A", "B", "C", "D")))

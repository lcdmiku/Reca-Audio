"""Audit the frozen cohorts and compute source-paired contrasts for A/B/C/D."""

from itertools import combinations
import json
from pathlib import Path
import sys

from paired_metrics import check_coverage, index, paired_summary
from run_base_stage import file_sha, jsonl, key


ARMS = ("t2a", "t2a_restore_aux", "t2a_restore_reason", "t2a_restore_reconstruction")
CONDITIONS = ("both", "reason", "reconstruction")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_rows(path, values):
    with path.open("x", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(run, scratch, tta_path, edit20, edit60, source20, source60):
    inputs = run / "data"
    inputs.mkdir()
    tta = jsonl(tta_path)
    edit = [jsonl(path / "data/editor.jsonl") for path in (edit20, edit60)]
    assert len(index(tta, "AudioCaps")) == 100
    assert [len(cohort) for cohort in edit] == [20, 60]
    all_edit = index(edit[0] + edit[1], "MMAE")
    assert len({row["audio_sha256"] for row in all_edit.values()}) == 80
    tokens = scratch / "source_tokens"
    tokens.mkdir()
    for size, cohort, prior, cache in zip((20, 60), edit, (edit20, edit60), (source20, source60), strict=True):
        folder = inputs / f"edit{size}"
        folder.mkdir()
        for name in ("editor.jsonl", "judge_meta.json"):
            (folder / name).write_bytes((prior / "data" / name).read_bytes())
        for row in cohort:
            assert file_sha(Path(row["audio"])) == row["audio_sha256"]
            for stream in ("reason", "semantic"):
                name = f"{key(row['id'])}_{stream}.pt"
                assert (cache / name).is_file()
                (tokens / name).symlink_to(cache / name)
    for i in range(2):
        write_rows(inputs / f"tta{i}.jsonl", ({k: r[k] for k in ("id", "caption")} for r in tta[i::2]))
        write_rows(inputs / f"edit{i}.jsonl", edit[0][i::2] + edit[1][i::2])


def split_edit(run, scratch):
    cohorts = {n: index(jsonl(run / f"data/edit{n}/editor.jsonl"), f"edit{n}") for n in (20, 60)}
    for arm in ARMS[2:]:
        for part in range(2):
            editor = scratch / "work" / arm / str(part) / "edit"
            for size, ids in cohorts.items():
                out = scratch / f"cohort{size}" / arm / f"shard{part}"
                for stage in ("ar", "decode"):
                    (out / stage).mkdir(parents=True)
                    records = jsonl(editor / stage / "results.jsonl")
                    write_rows(out / stage / "results.jsonl", (row for row in records if row["id"] in ids))


def contrast(rows, samples, metric, *, valid=None, arms=ARMS):
    pairs = {}
    for left, right in combinations(arms, 2):
        cohort = rows if valid is None else [r for r in rows if all(valid[arm][r["id"]] for arm in (left, right))]
        pairs[f"{right}_minus_{left}"] = paired_summary(
            cohort, *[[samples[arm][row["id"]] for row in cohort] for arm in (left, right)], metric
        ) if cohort else None
    return pairs


def tta(run):
    cohort = jsonl(run / "tta/common_manifest.jsonl")
    expected = index(cohort, "common AudioCaps")
    raw = {arm: read(run / "tta" / arm / "metrics.json") for arm in ARMS}
    per_item = {arm: index(record["per_item"], arm) for arm, record in raw.items()}
    controls = index(jsonl(run / "tta" / ARMS[0] / "ar.jsonl"), "frozen native text")
    for arm, rows in per_item.items():
        check_coverage(expected, rows, arm)
        ar = index(jsonl(run / "tta" / arm / "ar.jsonl"), arm)
        check_coverage(controls, ar, arm)
        assert all(row[field] == controls[sample][field] for sample, row in ar.items()
                   for field in ("seed", "prefix_sha256"))
        for scorer in ("clap_checkpoint_sha256", "passt_checkpoint_sha256", "passt_source_sha256", "checkpoint_sha256"):
            assert raw[arm]["means"][scorer] == raw[ARMS[0]]["means"][scorer]
        for r in rows.values():
            ref = per_item[ARMS[0]][r["id"]]
            assert all(r[field] == ref[field] for field in ("caption", "reference", "evaluated_frames", "clap_crop_seed"))
    write(run / "tta/results.json", dict(
        common=len(cohort), coverage=read(run / "tta/coverage.json"), scores={arm: x["means"] for arm, x in raw.items()},
        CLAP=contrast(cohort, per_item, "clap_nonfusion"), PaSST_KL=contrast(cohort, per_item, "kl_passt_stable_audio")
    ))


def edit(run, history, size):
    folder = run / f"edit{size}"
    rows = jsonl(run / f"data/edit{size}/editor.jsonl")
    expected = index(rows, "frozen Edit")
    meta = index(read(run / f"data/edit{size}/judge_meta.json"), "Rubrics")
    summaries = [read(path / "judge/summary.json") for path in (history, folder)]
    for field in ("metadata_sha256", "judge_seed", "batch", "concurrency", "temperature", "top_k_disabled",
                  "top_p", "max_new_tokens", "max_rubric_attempts"):
        assert summaries[0]["config"][field] == summaries[1]["config"][field], field
    for field in ("checkpoint_hashfile", "dtype", "checkpoint_revision", "backend", "tokenizer_padding_side"):
        assert summaries[0]["judge"][field] == summaries[1]["judge"][field], field
    samples, valid, official, media = {}, {}, {}, {}
    for i, arm in enumerate(ARMS):
        path = history if i < 2 else folder
        official[arm] = summaries[i // 2]["arms"][arm]
        judge = path / "judge" / arm
        raw = jsonl(judge / "results.jsonl")
        samples[arm] = index([dict(row, id=row["sample_id"], generated=int(row["has_prediction"]))
                              for row in read(judge / "per_sample.json")], arm)
        media[arm] = index(read(path / "predictions" / f"{arm}_media.json"), arm)
        for values in (samples[arm], media[arm]):
            check_coverage(expected, values, arm)
        assert {row["sample_id"] for row in raw} == set(expected)
        assert len(raw) == len({(row["sample_id"], row["rubric_id"]) for row in raw})
        assert all(len(row["scores"]) == (3 if samples[arm][row["sample_id"]]["generated"] else 0) for row in raw)
        valid[arm] = {sample: bool(row["generated"]) for sample, row in samples[arm].items()}
        for sample, row in media[arm].items():
            assert valid[arm][sample] == (row["status"] == "ok")
            original = media[ARMS[0]][sample]["editor"]
            assert row["editor"]["seed"] == original["seed"]
            if "prefix_sha256" in row["editor"] and "prefix_sha256" in original:
                assert row["editor"]["prefix_sha256"] == original["prefix_sha256"]
    groups = {"all": rows, "addition": [], "removal": [], "other": []}
    for row in rows:
        name = "+".join(sorted(op["operation"] for op in meta[row["id"]]["operations"]))
        groups[name if name in ("addition", "removal") else "other"].append(row)
    fields = dict(IFR="instruction_following", CR="consistency", EMR="exact_match")
    by_group = {}
    for group, subset in groups.items():
        if subset:
            by_group[group] = {
                "official": {tag: contrast(subset, samples, field)
                             for tag, field in dict(fields, Coverage="generated").items()},
                "jointly_generated": {tag: contrast(subset, samples, field, valid=valid) for tag, field in fields.items()},
            }
    candidates = {}
    for left, right in combinations(ARMS, 2):
        selection = []
        for row in groups["removal"]:
            sample = row["id"]
            if not valid[left][sample] or not valid[right][sample]:
                continue
            a, b = [samples[arm][sample] for arm in (left, right)]
            delta_ifr = b["instruction_following"] - a["instruction_following"]
            delta_cr = b["consistency"] - a["consistency"]
            if delta_ifr < 0 < delta_cr:
                selection.append(dict(id=sample, instruction=row["instruction"], source=row["audio"],
                                      outputs=[media[arm][sample]["raw_wav"] for arm in (left, right)],
                                      delta_ifr=delta_ifr, delta_cr=delta_cr))
        candidates[f"{right}_minus_{left}"] = selection
    write(folder / "results.json", dict(official=official, by_stratum=by_group,
             possible_removal_tradeoff=candidates, transport_errors=[x["transport_errors"] for x in summaries]))


def heldout(run, scratch, references, source_manifest, *, arms=ARMS, compare_arms=ARMS):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd

    def trim_mono(path, frames):
        wav, rate = sf.read(path, dtype="float32", always_2d=True)
        divisor = gcd(rate, 24000)
        return resample_poly(wav.mean(axis=1), 24000 // divisor, rate // divisor)[:frames]

    def logspec(wav, n):
        padded = np.pad(wav, (0, max(1024, n) - len(wav)))
        frames = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::256]
        magnitude = np.abs(np.fft.rfft(frames * np.hanning(1024)))
        return 20 * np.log10(np.maximum(magnitude, 1e-4))

    reference = index(jsonl(references), "original audio")
    source = jsonl(source_manifest)
    expected = index(source, "heldout")
    assert len(expected) == 20
    data = {}
    for row in source:
        original = reference[row["id"]]
        assert file_sha(Path(original["audio"])) == row["target_audio_sha256"]
        wav = trim_mono(original["audio"], row["target_samples_24k"])
        data[row["id"]] = (len(wav), logspec(wav, len(wav)))
    output = {}
    for condition in CONDITIONS:
        measured, valid, means = {}, {}, {}
        controls = None
        for arm in arms:
            folder = scratch / "heldout" / arm / condition
            decoded = index(jsonl(folder / "decode/results.jsonl"), arm)
            teacher = index(jsonl(folder / "teacher.jsonl"), arm)
            check_coverage(expected, decoded, arm)
            check_coverage(expected, teacher, arm)
            if "base" in arms:
                ar = index(jsonl(folder / "ar/results.jsonl"), f"{arm} AR")
                check_coverage(expected, ar, arm)
                conditioning = {sample: tuple(row[field] for field in ("seed", "prompt_index", "prefix_sha256",
                                                                      "reconstruction_frame_cap"))
                                for sample, row in ar.items()}
                if controls is not None and conditioning != controls:
                    raise ValueError(f"Restoration inputs differ from Base for {arm}/{condition}")
                controls = conditioning
            measured[arm], valid[arm] = {}, {}
            for sample, row in teacher.items():
                record = {s + "_nll": row[s + "_nll_sum"] / row[s + "_count"] for s in CONDITIONS[1:]}
                record["id"] = sample
                result = decoded[sample]
                valid[arm][sample] = result["status"] == "ok"
                record["generated"] = int(valid[arm][sample])
                if valid[arm][sample]:
                    assert file_sha(Path(result["wav"])) == result["wav_sha256"]
                    n, ref = data[sample]
                    wav = trim_mono(result["wav"], n)
                    record["padding_frames"] = n - len(wav)
                    record["lsd_db"] = float(np.sqrt(np.square(logspec(wav, n) - ref).mean(axis=1)).mean())
                measured[arm][sample] = record
            means[arm] = dict(generated=sum(valid[arm].values()), **{
                s + "_nll": sum(row[s + "_nll_sum"] for row in teacher.values()) /
                sum(row[s + "_count"] for row in teacher.values()) for s in CONDITIONS[1:]
            })
        output[condition] = dict(arms=means, per_item=measured, paired={
            metric: contrast(source, measured, metric, valid=valid if metric == "lsd_db" else None, arms=compare_arms)
            for metric in ("reason_nll", "reconstruction_nll", "lsd_db", "generated")
        })
    write(run / "heldout_results.json", output)


if __name__ == "__main__":
    stage, *arguments = sys.argv[1:]
    if stage == "edit":
        edit(Path(arguments[0]), Path(arguments[1]), int(arguments[2]))
    else:
        {"prepare": prepare, "split_edit": split_edit, "tta": tta, "heldout": heldout}[stage](*map(Path, arguments))

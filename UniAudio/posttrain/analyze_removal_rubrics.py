"""Analyze fixed Remove rubrics using the archived MMAE votes and manifests."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

from paired_metrics import check_coverage, index, paired_summary


ARMS = "ABCD"
METRICS = ("target_removal", "non_target_content", "ambient_background", "direct_residual")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def rubric_ids(numbers):
    return [f"R{number}" for number in numbers.split()]


def classify_mapping(row, sample):
    rubrics = {f"R{i}": rubric for i, rubric in enumerate(sample["rubrics"], 1)}
    selected = {metric: rubric_ids(row[metric]) for metric in METRICS[:-1]}
    target, preserved, ambient = (set(selected[metric]) for metric in METRICS[:-1])
    if not target or not preserved or target & preserved or ambient - preserved or (target | preserved) - rubrics.keys():
        raise ValueError(f"Invalid rubric selection for {row['id']}")
    residual = {}
    if row["direct_residual"]:
        number, wrong = row["direct_residual"].split(":")
        rubric_id = f"R{number}"
        if rubric_id not in target:
            raise ValueError(f"Direct residual rubric must be part of the target removal rubric set for {row['id']}")
        choices = rubrics[rubric_id]["wrong_choices"]
        residual = {rubric_id: [choices[int(choice) - 1] for choice in wrong.split("/")]}
    return selected, residual


def read_arm(folder, expected, expected_rubrics):
    observations = {}
    for row in read_jsonl(folder / "results.jsonl"):
        key = (row["sample_id"], row["rubric_id"])
        if key in observations:
            raise ValueError(f"Duplicate vote row for {folder.name} and {key}")
        rubric = expected_rubrics[key]
        if any(row[field] != rubric[field] for field in ("category", "question", "right_choice")):
            raise ValueError(f"Rubric metadata mismatch for {folder.name} and {key}")
        if row["has_prediction"] and (len(row["scores"]) != 3 or row["score"] != int(sum(row["scores"]) >= 2)):
            raise ValueError(f"Incomplete or inconsistent majority vote for {folder.name} and {key}")
        if not row["has_prediction"] and row["scores"]:
            raise ValueError(f"Unexpected votes on a failed prediction for {folder.name} and {key}")
        observations[key] = row
    check_coverage(expected_rubrics, observations, f"{folder.name} rubrics")
    files = list(folder.glob("*_media.json"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one media index in {folder}")
    media = index(read_json(files[0]), folder.name)
    check_coverage(expected, media, f"{folder.name} media")
    for (sample, _), row in observations.items():
        if bool(row["has_prediction"]) != (media[sample]["status"] == "ok"):
            raise ValueError(f"Media status mismatch for {folder.name} and {sample}")
    return observations, media


def residual_verdict(observation, residual_answers):
    votes = []
    for attempt in observation["attempts_detail"]:
        if attempt.get("score") not in (0, 1):
            continue
        options = dict(option.split(". ", 1) for option in attempt["choices"])
        answer = options[attempt["model_choice"]]
        vote = 1 if answer in residual_answers else 0 if answer == observation["right_choice"] else None
        votes.append(vote)
    for verdict in (0, 1):
        if votes.count(verdict) >= 2:
            return verdict
    return None


def analyze(folder, arms=ARMS):
    manifest = index(read_jsonl(folder / "editor.jsonl"), "MMAE")
    meta = index(read_json(folder / "judge_meta.json"), "MMAE judge metadata")
    check_coverage(manifest, meta, "judge metadata")
    expected_rubrics = {(sample, f"R{i}"): rubric for sample, row in meta.items()
                        for i, rubric in enumerate(row["rubrics"], 1)}
    sources = {sample: row for sample, row in manifest.items()
               if [op["operation"] for op in meta[sample]["operations"]] == ["removal"]}
    with (folder / "remove_rubrics.csv").open(encoding="utf-8", newline="") as stream:
        mapping = index(csv.DictReader(stream), "Remove rubric selection")
    check_coverage(sources, mapping, "Remove rubric selection")
    cases = {}
    eligible = {metric: 0 for metric in METRICS}
    all_arms = {arm: read_arm(folder / arm, manifest, expected_rubrics) for arm in arms}
    for sample, row in sources.items():
        selected, residual = classify_mapping(mapping[sample], meta[sample])
        selected["direct_residual"] = list(residual)
        for metric in METRICS:
            eligible[metric] += bool(selected[metric])
        case = {"id": sample, "audio_sha256": row["audio_sha256"], "source": row["audio"],
                "instruction": row["instruction"], "rubrics": selected, "residual_answers": residual, "arms": {}}
        for arm, (observations, media) in all_arms.items():
            generated = media[sample]["status"] == "ok"
            result = {"generated": generated, "wav": media[sample].get("raw_wav"), "rubric_scores": {}}
            for metric in METRICS:
                values = {key: observations[sample, key]["score"] for key in selected[metric]} if generated else {}
                result["rubric_scores"][metric] = values
                if metric == "direct_residual":
                    key = next(iter(values), None)
                    result[metric] = residual_verdict(observations[sample, key], residual[key]) if key else None
                else:
                    result[metric] = fmean(values.values()) if values else None
            case["arms"][arm] = result
        cases[sample] = case

    scores, paired = {}, {}
    for metric in METRICS:
        scores[metric], paired[metric] = {}, {}
        for arm in arms:
            eligible_cases = [case["arms"][arm] for case in cases.values() if case["rubrics"][metric]]
            count_generated = sum(item["generated"] for item in eligible_cases)
            values = [item[metric] for item in eligible_cases if item[metric] is not None]
            scores[metric][arm] = dict(mean=fmean(values) if values else None, valid=len(values),
                                       eligible=eligible[metric], generated=count_generated,
                                       unresolved=count_generated - len(values))
        for left, right in combinations(arms, 2):
            comparable = [case for case in cases.values()
                          if all(case["arms"][arm][metric] is not None for arm in (left, right))]
            lhs, rhs = [[dict(id=case["id"], **{metric: case["arms"][arm][metric]}) for case in comparable]
                        for arm in (left, right)]
            paired[metric][f"{right}_minus_{left}"] = paired_summary(comparable, lhs, rhs, metric) if comparable else None
    return dict(samples=len(cases), eligible=eligible, scores=scores, paired=paired, per_sample=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--with-base", action="store_true")
    args = parser.parse_args()
    analysis = analyze(args.folder, ("Base", *ARMS) if args.with_base else ARMS)
    with (args.folder / "remove_diagnostics.json").open("x", encoding="utf-8") as stream:
        json.dump(analysis, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

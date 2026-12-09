"""Validate complete MMAE smoke artifacts and summarize paired official scores."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from paired_metrics import check_coverage, index, paired_summary


MODES = ("source_instruction", "instruction_only", "copy")
METRICS = {"IFR": "instruction_following", "CR": "consistency", "EMR": "exact_match"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def summarize(run, judge_dir):
    manifest = read_jsonl(run/"data/editor.jsonl")
    expected = index(manifest, "editor manifest")
    if len(expected) != 20 or len({row["audio_sha256"] for row in manifest}) != 20:
        raise ValueError("Smoke requires 20 independent source audio files")
    report = read_json(judge_dir/"summary.json")
    scores, usable, arms = {}, {}, {}
    for mode in MODES:
        arm = judge_dir/mode
        sample_rows = {row["sample_id"]: row for row in read_json(arm/"per_sample.json")}
        media_rows = index(read_json(run/f"predictions/{mode}_media.json"), mode)
        check_coverage(expected, sample_rows, f"{mode} scorer")
        check_coverage(expected, media_rows, f"{mode} media")
        need_more_votes = {row["sample_id"] for row in read_jsonl(arm/"results.jsonl") if len(row["scores"]) < 3}
        audio_prefix, durations, trimmed, padded, failure_counts = [], [], [], [], Counter()
        for sample_id, row in media_rows.items():
            if bool(sample_rows[sample_id]["has_prediction"]) != (row["status"] == "ok"):
                raise ValueError(f"Prediction coverage mismatch for {mode}/{sample_id}")
            if row["status"] != "ok":
                failure_counts[row.get("stage", "unknown")] += 1
                continue
            if mode == "copy":
                if row["output_sha256"] != expected[sample_id]["audio_sha256"]:
                    raise ValueError(f"Copy source differs for {sample_id}")
                continue
            frames = row["editor"]["audio_prefix_frames"]
            if (frames > 0) != (mode == "source_instruction"):
                raise ValueError(f"Incorrect source-token routing for {mode}/{sample_id}")
            if row["scored_samples"] != expected[sample_id]["target_samples_24k"]:
                raise ValueError(f"Unexpected scoring duration for {mode}/{sample_id}")
            audio_prefix.append(frames)
            durations.append(row["raw_samples"]/24000)
            trimmed.append(row["trimmed_samples"]/24000)
            padded.append(row["padding_samples"]/24000)
        arms[mode] = dict(report["arms"][mode], failure_counts=failure_counts,
                          metric_denominators={label: sum(row[key] is not None for row in sample_rows.values())
                                               for label, key in METRICS.items()},
                          incomplete_vote_samples=sorted(need_more_votes),
                          median_audio_prefix_frames=median(audio_prefix) if audio_prefix else None,
                          median_raw_seconds=median(durations) if durations else None,
                          trimmed_count=sum(value > 0 for value in trimmed),
                          padded_count=sum(value > 0 for value in padded),
                          total_trimmed_seconds=sum(trimmed), total_padded_seconds=sum(padded))
        scores[mode] = sample_rows
        usable[mode] = {sample_id for sample_id, row in sample_rows.items()
                        if row["has_prediction"] and sample_id not in need_more_votes}
    comparisons = {}
    for base in ("copy", "instruction_only"):
        common = usable["source_instruction"] & usable[base]
        comparisons[base] = {}
        for label, key in METRICS.items():
            cohort = [row for row in manifest if row["id"] in common
                      and all(scores[mode][row["id"]][key] is not None for mode in (base, "source_instruction"))]
            if not cohort:
                comparisons[base][label] = None
                continue
            lhs = [dict(id=row["id"], value=scores[base][row["id"]][key]) for row in cohort]
            rhs = [dict(id=row["id"], value=scores["source_instruction"][row["id"]][key]) for row in cohort]
            comparisons[base][label] = paired_summary(cohort, lhs, rhs, "value")
    return dict(arms=arms, source_instruction_minus=comparisons,
                official_runtime=report["judge"], generation_failures=sum(arm["failed_predictions"] for arm in arms.values()),
                judge_peak_allocated=report["peak_allocated"], judge_transport_errors=report["transport_errors"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "judge", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    data = summarize(args.run, args.judge)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")

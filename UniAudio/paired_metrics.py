"""Pair complete per-item metric outputs against a frozen manifest."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from prepare_base_data import SEED, jsonl


def index(rows, label):
    result = {}
    for row in rows:
        key = str(row["id"])
        if key in result:
            raise ValueError(f"Duplicate {label} ID: {key}")
        result[key] = row
    return result


def check_coverage(expected, actual, label):
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f"{label} coverage mismatch, missing {len(missing)} {missing[:8]}, extra {len(extra)} {extra[:8]}")


def paired_summary(manifest, base, candidate, metric, samples=5000, seed=SEED):
    keys = index(manifest, "manifest")
    base = index(base, "base")
    candidate = index(candidate, "candidate")
    if not keys or samples < 1:
        raise ValueError("Manifest and bootstrap must be nonempty")
    check_coverage(keys, base, "base")
    check_coverage(keys, candidate, "candidate")

    groups, pairs = defaultdict(list), []
    for key, item in keys.items():
        lhs, rhs = base[key].get(metric), candidate[key].get(metric)
        if any(not isinstance(value, (float, int)) or not math.isfinite(value) for value in (lhs, rhs)):
            raise ValueError(f"Both runs require a finite {metric} value for {key}")
        group = item.get("source_group") or item.get("audio_sha256") or key
        delta = rhs - lhs
        groups[group].append(delta)
        pairs.append(dict(id=key, source_group=group, base=lhs, candidate=rhs, delta=delta))

    rng = random.Random(seed)
    group_stats = [(sum(values), len(values)) for values in groups.values()]
    draws = []
    for _ in range(samples):
        sampled = rng.choices(group_stats, k=len(group_stats))
        draws.append(sum(total for total, _ in sampled) / sum(count for _, count in sampled))
    draws.sort()
    ci = [draws[math.floor((samples - 1) * p)] for p in (0.025, 0.975)] if len(groups) > 1 else None
    return dict(metric=metric, pairs=len(pairs), independent_groups=len(groups), seed=seed,
                mean_delta=fmean(row["delta"] for row in pairs), ci95=ci, scores=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = paired_summary(jsonl(args.manifest), jsonl(args.base), jsonl(args.candidate), args.metric)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

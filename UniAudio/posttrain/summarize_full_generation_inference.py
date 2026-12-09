"""Verify paired generation coverage and frozen Base reproducibility."""

import argparse
import hashlib
import json
from pathlib import Path


def records(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    indexed = {row["id"]: row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f"Invalid sample coverage in {path}")
    return indexed


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_arm(root, arm, task, manifest):
    stage = root / arm / task
    ar = records(stage / "ar/results.jsonl")
    decoded = records(stage / "decode/results.jsonl")
    if ar.keys() != manifest.keys() or decoded.keys() != manifest.keys():
        raise ValueError(f"Incomplete result set for {arm}/{task}")
    for sample, row in decoded.items():
        if row["seed"] != ar[sample]["seed"]:
            raise ValueError(f"Different seeds for generation and decoding: {sample}")
        if row["status"] == "ok":
            if ar[sample]["status"] != "ok" or digest(Path(row["wav"])) != row["wav_sha256"]:
                raise ValueError(f"Unverified WAV for {arm}/{task}/{sample}")
    return ar, decoded


def summarize(root, archived_tta):
    old = {}
    for path in sorted(archived_tta.glob("tokens_*/results.jsonl")):
        chunk = records(path)
        if chunk.keys() & old.keys():
            raise ValueError("Archived T2A shards contain duplicate samples")
        old.update(chunk)

    result = {}
    for task in ("tta", "edit"):
        manifest = records(root / f"{task}.jsonl")
        base, base_decode = load_arm(root, "base", task, manifest)
        full, full_decode = load_arm(root, "full", task, manifest)
        for key, left in base.items():
            right = full[key]
            if left["seed"] != right["seed"] or (
                "prefix_sha256" in left and "prefix_sha256" in right
                and left["prefix_sha256"] != right["prefix_sha256"]
            ):
                raise ValueError(f"Unpaired generation prefix or seed: {task}/{key}")
            if task == "tta" and any(
                left[field] != old[key][field]
                for field in ("seed", "prefix_sha256", "reason_sha256", "reconstruction_sha256")
            ):
                raise ValueError(f"Base deviates from frozen T2A tokens: {key}")
        arms = {}
        for arm, ar, decoded in (("base", base, base_decode), ("full", full, full_decode)):
            arms[arm] = {
                "generated": sum(row["status"] == "ok" for row in ar.values()),
                "decoded": sum(row["status"] == "ok" for row in decoded.values()),
                **{
                    stage: sum(row[stage] for row in ar.values())
                    for stage in ("reason_bos", "reasoning_eos", "reconstruction_bos", "reconstruction_eos")
                },
                "rows": [{"ar": ar[key], "decode": decoded[key]} for key in manifest],
            }
        result[task] = {"n": len(manifest), "base_verified_against_archive": len(manifest) if task == "tta" else None,
                        "arms": arms}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "archived-tta", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summarize(args.run, args.archived_tta), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

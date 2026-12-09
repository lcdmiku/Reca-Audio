"""Freeze a separate MMAE evaluation cohort for the equal-T2A-dose A/B."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import soundfile as sf

from paired_metrics import index
from prepare_smoke import HF_REVISION, MMAE_REVISION, fetch, rank_sound, unpack, validate_editor
from run_base_stage import file_sha, jsonl


def prepare(args):
    selection = json.loads(args.smoke.with_name("selection.json").read_text(encoding="utf-8"))
    digest = file_sha(args.metadata)
    if digest != selection["official_metadata_sha256"]:
        raise ValueError("Official MMAE metadata differs from the prior benchmark")
    old = jsonl(args.smoke)
    train = jsonl(args.training)
    if len(index(old, "smoke")) != 20 or len(index(train, "training")) != 2048:
        raise ValueError("Unexpected earlier evaluation or training cohort")
    excluded_ids = {row["id"] for row in old + train}
    excluded_ids.update(row["youtube_id"] for row in train)
    train_hashes = {row[field] for row in train for field in ("source_sha256", "audio_sha256")}
    excluded_hashes = train_hashes | {row["audio_sha256"] for row in old}
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))

    selected, judge, counts, skips = [], [], Counter(), []
    operations = Counter()
    for operation, entry in rank_sound(metadata, args.seed):
        group = operation if operation in ("addition", "removal") else "other"
        if counts[group] == args.per_group or entry["id"] in excluded_ids:
            continue
        instruction, relative = unpack(entry)
        path = fetch(relative, args.audio_root).resolve()
        sha = file_sha(path)
        info = sf.info(path)
        reason = "sha_overlap" if sha in excluded_hashes else "duration" if not 0.5 <= info.duration <= 20 else None
        if reason:
            skips.append(dict(id=entry["id"], reason=reason))
            continue
        row = dict(id=entry["id"], instruction=instruction, audio=str(path), audio_sha256=sha,
                   target_samples_24k=math.ceil(info.frames * 24000 / info.samplerate))
        validate_editor(row)
        selected.append(row)
        judge.append(entry)
        counts[group] += 1
        operations[operation] += 1
        excluded_ids.add(entry["id"])
        excluded_hashes.add(sha)
        if len(selected) == 3 * args.per_group:
            break
    if len(selected) != 3 * args.per_group or set(counts) != {"addition", "removal", "other"}:
        raise ValueError(f"Insufficient eligible independent clips: {counts}")
    args.out.mkdir(parents=True, exist_ok=False)
    payloads = {
        "editor.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        "judge_meta.json": json.dumps(judge, ensure_ascii=False, indent=2) + "\n",
    }
    for name, value in payloads.items():
        (args.out / name).write_text(value, encoding="utf-8")
    report = dict(items=len(selected), strata=dict(counts), operations=dict(operations), seed=args.seed,
                  metadata_revision=MMAE_REVISION, dataset_revision=HF_REVISION, metadata_sha256=digest,
                  excluded_manifest_sha256=file_sha(args.smoke), training_manifest_sha256=file_sha(args.training),
                  skipped=skips, manifest_hashes={name:hashlib.sha256(value.encode()).hexdigest()
                                                 for name,value in payloads.items()})
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "selection.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "smoke", "training", "audio-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=20)
    parser.add_argument("--seed", type=int, default=260607229)
    options = parser.parse_args()
    if options.per_group <= 0:
        parser.error("--per-group must be positive")
    prepare(options)

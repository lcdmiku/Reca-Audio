"""Freeze the AudioCaps train order and only materialize the requested encode range."""

import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf


SEED = 26061206
EXPOSURES = 2048
TRAIN_SHA = "7ed7039bcc20303f2d2277cf30d3bada1c70e86d2923c7aab70e3af5f4364030"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(args):
    if sha(args.train) != TRAIN_SHA:
        raise ValueError("Unexpected train manifest revision")
    rows = [json.loads(line) for line in args.train.read_text(encoding="utf-8").splitlines()]
    rows.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['id']}".encode()).hexdigest())
    selected = rows[:EXPOSURES]
    if len({r["youtube_id"] for r in selected}) != EXPOSURES or len({r["sha256"] for r in selected}) != EXPOSURES:
        raise ValueError("The ordered train cohort must have unique videos and source files")
    if not 0 <= args.start < args.end <= EXPOSURES:
        raise ValueError("Invalid requested training interval")
    order = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in selected).encode()
    if args.order.exists():
        if args.order.read_bytes() != order:
            raise ValueError("The existing training order has changed")
    else:
        with args.order.open("xb") as file:
            file.write(order)
    args.crops.mkdir(parents=True, exist_ok=False)
    manifest = []
    for position in range(args.start, args.end):
        row = selected[position]
        source = (args.repo/row["audio"]).resolve()
        if not source.is_relative_to(args.train.parent.resolve()) or sha(source) != row["sha256"]:
            raise ValueError(f"Source digest or path changed for {row['id']}")
        metadata = sf.info(source)
        limit = 10 * metadata.samplerate
        clip = source
        if metadata.frames > limit:
            clip = args.crops/f"{row['id']}.flac"
            signal, rate = sf.read(source, frames=limit, dtype="int16", always_2d=True)
            sf.write(clip, signal, rate, subtype="PCM_16")
        manifest.append(dict(id=str(row['id']), caption=row["caption"], audio=str(clip), audio_sha256=sha(clip),
                             source_sha256=row["sha256"], youtube_id=row["youtube_id"], position=position,
                             seconds=min(metadata.frames, limit)/metadata.samplerate))
    with args.out.open("x", encoding="utf-8") as file:
        for row in manifest:
            file.write(json.dumps(row, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "repo", "out", "order", "crops"):
        p.add_argument(f"--{name}", type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, required=True)
    prepare(p.parse_args())

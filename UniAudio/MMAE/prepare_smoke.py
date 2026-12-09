"""Freeze twenty public MMAE environmental sound examples and separate editor/judge data."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MMAE_REVISION = "65c06372aa3f4bfd5a6131be0078de10377200a0"
HF_REVISION = "9c5de09799dcabe124f62bc8dd4e5f936709608f"
SOURCE = f"https://hf-mirror.com/datasets/BoJack/MMAE/resolve/{HF_REVISION}"
EDITOR_FIELDS = frozenset(("id", "instruction", "audio", "audio_sha256", "target_samples_24k"))


def unpack(item):
    turns = item["messages"]
    if len(turns) != 1 or turns[0]["role"] != "user":
        return None
    parts = turns[0]["content"]
    instructions = [part["text"] for part in parts if part["type"] == "text"]
    sources = [part["audio_url"] for part in parts if part["type"] == "audio"]
    if len(instructions) != 1 or not instructions[0].strip() or len(sources) != 1 or len(parts) != 2:
        return None
    path = PurePosixPath(sources[0])
    if path.parts != ("wav", item["id"], "audio1.wav"):
        raise ValueError(f"Unexpected source path for {item['id']}: {path}")
    return instructions[0], path


def rank_sound(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        if row["complexity"] != "single" or row["modality"] != "sound":
            continue
        if unpack(row) is not None:
            operations = "+".join(sorted(o["operation"] for o in row["operations"]))
            groups[operations].append(row)
    for aligned in groups.values():
        aligned.sort(key=lambda i: hashlib.sha256(f"{seed}:{i['id']}".encode()).digest())
    for rank in range(max(map(len, groups.values()))):
        for group in sorted(groups):
            if rank < len(groups[group]):
                yield group, groups[group][rank]


def fetch(relative, audio_root):
    path = audio_root.joinpath(*relative.parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        temp = path.with_suffix(".wav.part")
        for attempt in range(6):
            try:
                request = Request(f"{SOURCE}/{relative}", headers={"User-Agent": "UniAudio-MMAE-smoke/1"})
                with urlopen(request, timeout=40) as response:
                    data = response.read(20_000_001)
                if len(data) > 20_000_000:
                    raise ValueError(f"Source exceeds maximum byte size for {relative}")
                break
            except OSError as exc:
                if attempt == 5 or (isinstance(exc, HTTPError) and exc.code in (400, 401, 403, 404)):
                    raise
                time.sleep(min(32, 2 ** (attempt+1)))
        temp.write_bytes(data)
        temp.rename(path)
    return path


def validate_editor(row):
    if row.keys() != EDITOR_FIELDS:
        raise ValueError(f"Unexpected field in editor input {row.get('id')}")
    if not row["instruction"].strip() or not 1 <= row["target_samples_24k"] <= 480_000:
        raise ValueError(f"Invalid editor input {row['id']}")


def main(args):
    import soundfile as sf

    data = json.loads(args.metadata.read_text())
    if len(data) != 2000 or sum(r["complexity"] == "single" for r in data) != 1003:
        raise ValueError("Unexpected official sample count")
    rows, judge, omitted, operations = [], [], [], Counter()
    for group, row in rank_sound(data, args.seed):
        instruction, relative = unpack(row)
        source = fetch(relative, args.audio_root)
        info = sf.info(source)
        if not 0.5 <= info.duration <= 20:
            omitted.append(dict(id=row["id"], seconds=info.duration, reason="duration_filter"))
            continue
        record = dict(id=row["id"], instruction=instruction, audio=str(source.resolve()),
                      audio_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      target_samples_24k=math.ceil(info.frames * 24000 / info.samplerate))
        validate_editor(record)
        rows.append(record)
        judge.append(row)
        operations[group] += 1
        if len(rows) == 20:
            break
    if len(rows) != 20 or len({r["audio_sha256"] for r in rows}) != 20:
        raise ValueError("Expected twenty unique sources for the frozen smoke")
    args.out.mkdir(exist_ok=False, parents=True)
    payload = {
        "editor.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        "judge_meta.json": json.dumps(judge, ensure_ascii=False, indent=2) + "\n",
    }
    for name, content in payload.items():
        (args.out / name).write_text(content, encoding="utf-8")
    report = dict(rows=len(rows), official_metadata_sha256=hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
                  metadata_revision=MMAE_REVISION, dataset_revision=HF_REVISION, seed=args.seed,
                  audio_root=str(args.audio_root.resolve()), operation_counts=operations,
                  duration_filter_seconds=[0.5, 20], duration_filtered=omitted,
                  min_source_seconds=min(r["target_samples_24k"]/24000 for r in rows),
                  max_source_seconds=max(r["target_samples_24k"]/24000 for r in rows),
                  files={name:hashlib.sha256((args.out/name).read_bytes()).hexdigest() for name in payload})
    (args.out/"selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("metadata", "audio_root", "out"):
        parser.add_argument("--"+field.replace("_","-"), type=Path, required=True)
    parser.add_argument("--seed", type=int, default=260607229)
    main(parser.parse_args())

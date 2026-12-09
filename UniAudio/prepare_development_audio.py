"""Materialize fixed development and codec candidates from local data sources."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from prepare_base_data import choose, file_sha, jsonl


def parquet_rows(paths, columns):
    for path in sorted(paths):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=8, columns=columns):
            for row in batch.to_pylist():
                yield row


def write_audio(raw, path):
    if not raw or not raw.get("bytes"):
        raise ValueError(f"No embedded audio for {path}")
    audio, rate = sf.read(io.BytesIO(raw["bytes"]), dtype="float32")
    if not len(audio) or not np.isfinite(audio).all() or rate < 8000:
        raise ValueError(f"Invalid waveform for {path}")
    sf.write(path, audio, rate, subtype="PCM_16")


def extract_validation(paths, official, out):
    with official.open(encoding="utf-8-sig", newline="") as stream:
        expected = {row["audiocap_id"]: row for row in csv.DictReader(stream)}
    output = out / "audiocaps_validation_ref"
    output.mkdir()
    emitted = 0
    for item in parquet_rows(paths, ("audiocap_id", "youtube_id", "start_time", "caption", "audio")):
        item_id = str(item["audiocap_id"])
        match = expected.get(item_id)
        if match is None or (item["youtube_id"], str(item["start_time"])) != (match["youtube_id"], match["start_time"]):
            raise ValueError(f"AudioCaps validation metadata mismatch for {item_id}")
        path = output / f"{item_id}.wav"
        if path.exists():
            raise ValueError(f"Duplicate AudioCaps validation ID {item_id}")
        write_audio(item["audio"], path)
        emitted += 1
    return emitted


def extract_music(paths, embargo_videos, out):
    output = out / "music_development_audio"
    output.mkdir()
    rows = []
    for item in parquet_rows(paths, ("index", "start_s", "caption", "audio")):
        video = Path(item["index"]).stem
        start = int(float(item["start_s"]))
        if video in embargo_videos:
            continue
        if len(video) != 11 or not all(char.isalnum() or char in "_-" for char in video):
            raise ValueError(f"Invalid MusicCaps video ID {video!r}")
        path = output / f"{video}_{start}.wav"
        if path.exists():
            raise ValueError(f"Duplicate MusicCaps clip {video}_{start}")
        write_audio(item["audio"], path)
        rows.append(dict(id=f"musiccaps:{video}_{start}", domain="music", audio=str(path),
                         source_group=f"youtube:{video}:{start}", caption=item["caption"]))
    return rows


def prepare(args):
    args.repo = args.repo.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    val = args.repo / "runs/Benchmark/_data/audiocaps/official_train_scale_v1/official_val.csv"
    validation_count = extract_validation(args.validation, val, args.out)
    embargo = {
        row["source_group"].split(":")[1]
        for manifest in ("audiocaps_test.jsonl", "musiccaps_test.jsonl")
        for row in jsonl(args.inventory / manifest)
        if row.get("source_group", "").startswith("youtube:")
    }
    dev = extract_music(args.music, embargo, args.out)
    qa_manifest = args.repo / "runs/Benchmark/MMSU/items.jsonl"
    if qa_manifest.is_file():
        eligible = choose(jsonl(qa_manifest), 200, "mmsu_development_candidates")
        for row in eligible:
            path = args.repo / row["audio"]
            if path.is_file() and path.stat().st_size:
                dev.append(dict(row, id=f"mmsu:{row['id']}", domain="qa", audio=str(path),
                                source_group=f"mmsu:{row['id']}", answer=row["answer_gt"],
                                choices=[row[f"choice_{letter}"] for letter in "abcd"]))
    with (args.out / "development_candidates.jsonl").open("x", encoding="utf-8") as stream:
        for row in dev:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = dict(validation_audio=validation_count, music_candidates=sum(r["domain"] == "music" for r in dev),
                  qa_candidates=sum(r["domain"] == "qa" for r in dev), mmsu_source=str(qa_manifest),
                  parquet_sha256={str(p): file_sha(p) for p in args.validation + args.music})
    (args.out / "source_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--music", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())

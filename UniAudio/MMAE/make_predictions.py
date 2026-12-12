"""Prepare official MMAE predictions from the frozen, rubric-isolated editor outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from paired_metrics import check_coverage, index
from prepare_smoke import validate_editor
from run_base_stage import file_sha, jsonl, key, write_json


MODES = ("source_instruction", "instruction_only", "copy")


def prepare_one(mode, row, decoded, score_dir):
    src = Path(row["audio"])
    if file_sha(src) != row["audio_sha256"]:
        raise ValueError(f"Source file digest changed for {row['id']}")
    if mode == "copy":
        return src, dict(status="ok", mode=mode, output_sha256=row["audio_sha256"], id=row["id"])
    if decoded["status"] != "ok":
        return None, dict(id=row["id"], mode=mode, status="failed", stage=decoded.get("stage", "decode"),
                          error=decoded.get("error"))

    raw_path = Path(decoded["wav"])
    if file_sha(raw_path) != decoded["wav_sha256"]:
        raise ValueError(f"Generated file digest changed for {row['id']}/{mode}")
    raw, rate = sf.read(raw_path, dtype="float32", always_2d=True)
    if rate != 24000 or len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError(f"Invalid generated waveform for {row['id']}/{mode}")
    length = row["target_samples_24k"]
    padding = max(0, length-len(raw))
    target = np.pad(raw[:length], ((0, padding), (0, 0))) if padding else raw[:length]
    score = score_dir/f"{key(row['id'])}.wav"
    sf.write(score, target, rate, subtype="FLOAT")
    return score, dict(id=row["id"], mode=mode, status="ok", raw_wav=str(raw_path),
                       raw_wav_sha256=decoded["wav_sha256"], output_sha256=file_sha(score),
                       raw_samples=len(raw), scored_samples=length, padding_samples=padding,
                       trimmed_samples=max(0, len(raw)-length))


def run(args):
    editor = index(jsonl(args.editor), "editor")
    judge = index(json.loads(args.judge_meta.read_text()), "judge")
    check_coverage(editor, judge, "judge metalist")
    args.out.mkdir(parents=True, exist_ok=False)
    for mode in args.modes:
        score_dir = args.audio_out/mode
        score_dir.mkdir(parents=True, exist_ok=False)
        decoded, generated = {}, {}
        if mode != "copy":
            decoded = index([row for path in sorted((args.work/mode).glob("shard*/decode/results.jsonl"))
                             for row in jsonl(path)], f"{mode} decoded")
            generated = index([row for path in sorted((args.work/mode).glob("shard*/ar/results.jsonl"))
                               for row in jsonl(path)], f"{mode} generated")
            check_coverage(editor, decoded, f"{mode} decoding")
            check_coverage(editor, generated, f"{mode} generation")
        rows, statuses = [], []
        for sample_id, row in editor.items():
            validate_editor(row)
            output, status = prepare_one(mode, row, decoded.get(sample_id), score_dir)
            messages = list(judge[sample_id]["messages"])
            if output is not None:
                messages.append(dict(role="assistant", content=[dict(type="audio", audio_url=str(output.resolve()))]))
            rows.append(dict(id=sample_id, messages=messages))
            if mode != "copy":
                status["editor"] = generated[sample_id]
            statuses.append(status)
        write_json(args.out/f"{mode}.json", rows)
        write_json(args.out/f"{mode}_media.json", statuses)
        print(mode, sum(row["status"] == "ok" for row in statuses), len(statuses), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("work", "editor", "judge_meta", "audio_out", "out"):
        parser.add_argument("--"+field.replace("_","-"), type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=(*MODES, "reca", "t2a", "mix", "restore_reconstruction",
                                                      "restore_both", "t2a_restore_aux", "t2a_restore_reason",
                                                      "t2a_restore_reconstruction"), default=MODES)
    run(parser.parse_args())

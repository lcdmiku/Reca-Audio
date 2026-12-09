"""Isolate failed or out-of-range edit outputs before invoking the frozen Codec."""

import argparse
import json
from pathlib import Path

import torch

from paired_metrics import check_coverage, index
from run_base_stage import jsonl, key, load_tokens


RECONSTRUCTION_CODEBOOK_SIZE = 8192  # Frozen AudioDiffusion1D reconstruction VQ.


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")


def check(manifest, ar, out):
    rows = index(jsonl(manifest), "shard manifest")
    generated = index(jsonl(ar/"results.jsonl"), "AR results")
    check_coverage(rows, generated, "AR results")
    valid, invalid = [], []
    for sample_id, row in rows.items():
        record = generated[sample_id]
        error, stage = record.get("error"), "ar"
        if record["status"] == "ok":
            _, reconstruction = load_tokens(torch, ar/"tokens", key(sample_id))
            low, high = int(reconstruction.min()), int(reconstruction.max())
            if low >= 0 and high < RECONSTRUCTION_CODEBOOK_SIZE:
                valid.append(row)
                continue
            error = f"Generated reconstruction indices [{low}, {high}] exceed Codec bound [0, 8192)"
            stage = "codec_index_validation"
        invalid.append(dict(id=sample_id, status="failed", error=error, stage=stage))
    out.mkdir(exist_ok=False)
    write_jsonl(out/"valid.jsonl", valid)
    write_jsonl(out/"invalid.jsonl", invalid)
    print(f"Codec validation accepted {len(valid)} and rejected {len(invalid)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "ar", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    check(args.manifest, args.ar, args.out)

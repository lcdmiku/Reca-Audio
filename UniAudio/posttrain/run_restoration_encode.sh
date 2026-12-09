#!/usr/bin/env bash
set -euo pipefail

root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_restoration.* && -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
pooled="$root/posttrain/lora_audio_v1"
shared="$root/baselines/base_v1_10s/source_v1"
py="$root/venv/bin/python"
export PYTHONPATH="$shared" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

sha256sum --check "$run/prepare_source.sha256"
"$py" "$source_dir/prepare_restoration.py" --target "$pooled/full_manifest.jsonl" \
    --audio "$scratch/source_audio" --out "$run/data"
cat "$run/data/part_"{0,1,2,3}.jsonl > "$run/source_manifest.jsonl"

encode() (
    export CUDA_VISIBLE_DEVICES="$1"
    "$py" "$shared/run_base_stage.py" encode --task reconstruction --manifest "$run/data/part_$2.jsonl" \
        --upstream "$root/upstream" --weights "$root/weights/29690cd_ep3" --legacy-fairseq --out "$scratch/codec_$2"
)

declare -A running=()
next=0 completed=0
while (( completed < 4 )); do
    for card in "${!running[@]}"; do
        pid=${running[$card]}
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid"
            unset 'running[$card]'
            completed=$((completed + 1))
        fi
    done
    mapfile -t cards < <(nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2 ~ /V100/ && $3+0 < 64 && $4+0 < 10 {print $1}')
    for card in "${cards[@]}"; do
        if (( next == 4 )); then break; fi
        if [[ -v running[$card] ]]; then continue; fi
        printf '%s source shard=%s GPU=%s\n' "$(date -Is)" "$next" "$card"
        encode "$card" "$next" > "$run/encode_$next.log" 2>&1 &
        running[$card]=$!
        next=$((next + 1))
    done
    if (( completed < 4 )); then sleep 10; fi
done

mkdir "$scratch/source_tokens"
"$py" - "$run" "$scratch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

run, scratch = map(Path, sys.argv[1:])
with (run / "source_tokens_receipt.jsonl").open("x", encoding="utf-8") as stream:
    for i in range(4):
        folder = scratch / f"codec_{i}"
        rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
        manifest = [json.loads(line) for line in (run / "data" / f"part_{i}.jsonl").read_text().splitlines()]
        if len(rows) != len(manifest) or len(rows) != 512:
            raise ValueError("Incomplete source Codec output")
        for result, source in zip(rows, manifest, strict=True):
            if result["id"] != source["id"] or result["status"] != "ok":
                raise ValueError(f"Unverified source Codec result for {source['id']}")
            digests = {}
            for kind in ("reason", "semantic"):
                name = f"{source['id']}_{kind}.pt"
                path = folder / "tokens" / name
                with path.open("rb") as file:
                    digests[kind] = hashlib.file_digest(file,"sha256").hexdigest()
                (scratch / "source_tokens" / name).hardlink_to(path)
            stream.write(json.dumps(dict(id=source["id"], audio_sha256=source["audio_sha256"], **digests)) + "\n")
PY
date -Is > "$run/SOURCE_TOKENS_READY"

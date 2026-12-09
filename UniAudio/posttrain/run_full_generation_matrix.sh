#!/usr/bin/env bash
set -euo pipefail

root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_full_matrix.* && -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
py="$root/venv/bin/python"
previous="$root/posttrain/lora_audio_v1"
tokens="$(cat "$previous/scratch.path")/full_tokens"
weights="$root/weights/29690cd_ep3"
export PYTHONPATH="$source_dir:$root/baselines/base_v1_10s/source_v1"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

exec 9>"$run/matrix.lock"
flock -n 9
sha256sum --check "$run/source.sha256"
"$py" - "$previous/full_manifest.jsonl" "$previous/train_order.jsonl" "$tokens" <<'PY'
import json
from pathlib import Path
import sys

def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

manifest, order = map(rows, sys.argv[1:3])
tokens = Path(sys.argv[3])
assert len(manifest) == len(order) == 2048
for index, (row, expected) in enumerate(zip(manifest, order, strict=True)):
    assert row["position"] == index
    assert (row["id"], row["caption"], row["source_sha256"]) == (
        expected["id"], expected["caption"], expected["sha256"])
    assert all((tokens / f"{row['id']}_{suffix}.pt").is_file() for suffix in ("reason", "semantic"))
PY

for arm in reca t2a mix; do
    mkdir -p "$run/$arm" "$scratch/$arm"
    if test -s "$run/$arm/result.json"; then
        test -s "$scratch/$arm/$(cat "$scratch/$arm/LATEST")/COMMITTED.json"
        continue
    fi
    while true; do
        mapfile -t cards < <(nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '$2 ~ /V100/ && $3+0<64 && $4+0<10 {print $1}')
        if (( ${#cards[@]} >= 4 )); then break; fi
        printf '%s waiting for four idle V100s for %s\n' "$(date -Is)" "$arm"
        sleep 30
    done
    export CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]:0:4}")
    printf '%s arm=%s CUDA_VISIBLE_DEVICES=%s\n' "$(date -Is)" "$arm" "$CUDA_VISIBLE_DEVICES"
    "$py" -m torch.distributed.run --standalone --nproc_per_node=4 "$source_dir/full_generation_train.py" \
        --arm "$arm" --upstream "$root/upstream" --weights "$weights" \
        --manifest "$previous/full_manifest.jsonl" --tokens "$tokens" \
        --reca-prompt-bank "$source_dir/const.py" --out "$run/$arm" \
        --checkpoints "$scratch/$arm" --checkpoint-every 64 >> "$run/$arm/train.log" 2>&1
    test -s "$run/$arm/result.json"
done
date -Is > "$run/TRAINING_COMPLETE"

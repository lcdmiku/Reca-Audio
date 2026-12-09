#!/usr/bin/env bash
set -euo pipefail

root=$1
run=$2
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_full_eval.* && -O "$scratch" ]]
baseline="$root/baselines/base_v1_10s"
shared="$baseline/source_v1"
edit="$root/mmae/lora_transfer_v1"
edit_scratch=$(cat "$edit/scratch.path")
py="$root/venv/bin/python"
model_args=(--upstream "$root/upstream" --weights "$root/weights/29690cd_ep3")
export PYTHONPATH="$source_dir:$shared:$root/posttrain/lora_audio_v1/source:$edit/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

test -s "$scratch/export/generation_fp32.pt"
cp "$scratch/export/receipt.json" "$run/export_receipt.json"
cp "$edit/data/shard_0.jsonl" "$run/edit.jsonl"
"$py" - "$baseline/manifests/development.ep3.tta/full.jsonl" "$run/tta.jsonl" <<'PY'
from itertools import islice
import json
import sys

with open(sys.argv[1], encoding="utf-8") as src, open(sys.argv[2], "x", encoding="utf-8") as dst:
    rows = [json.loads(line) for line in islice(src, 8)]
    if len(rows) != 8:
        raise ValueError("Expected eight frozen T2A samples")
    for row in rows:
        dst.write(json.dumps({key: row[key] for key in ("id", "caption")}) + "\n")
PY
mkdir "$run/logs"
mapfile -t devices < <(nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader,nounits |
    awk -F', ' '$2 ~ /V100/ && $3 < 128 {print $1}')
if (( ${#devices[@]} == 0 )); then
    echo "No idle V100" >&2
    exit 1
fi

run_pair() (
    set -euo pipefail
    local arm=$1 task=$2 device=$3
    local work="$scratch/$arm/$task"
    local out="$run/$arm/$task"
    local decode_task=TTA
    local -a args=()
    mkdir -p "$work" "$out"
    if [[ "$arm" == "full" ]]; then
        args+=(--generation "$scratch/export/generation_fp32.pt")
    fi
    if [[ "$task" == "edit" ]]; then
        decode_task=reconstruction
        args+=(--source-tokens "$edit_scratch/source_codec/tokens")
    fi
    export CUDA_VISIBLE_DEVICES="$device"
    "$py" "$source_dir/full_generation_inference_smoke.py" "${model_args[@]}" \
        --task "$task" --manifest "$run/$task.jsonl" --out "$work/ar" "${args[@]}"
    mkdir "$out/ar"
    cp "$work/ar/"{results.jsonl,summary.json,protocol.json} "$out/ar/"
    "$py" "$shared/run_base_stage.py" decode "${model_args[@]}" --task "$decode_task" \
        --manifest "$run/$task.jsonl" --legacy-fairseq --codec-steps 25 --precision float16 \
        --out "$work/decode" --input-tokens "$work/ar/tokens" || test -s "$work/decode/summary.json"
    mkdir "$out/decode"
    cp "$work/decode/"{results.jsonl,summary.json,protocol.json} "$out/decode/"
)

arms=(base full base full)
tasks=(tta tta edit edit)
failed=0
for ((offset=0; offset<4; offset+=${#devices[@]})); do
    pids=()
    for ((slot=0; slot<${#devices[@]} && offset+slot<4; slot++)); do
        index=$((offset+slot))
        arm=${arms[index]} task=${tasks[index]}
        run_pair "$arm" "$task" "${devices[slot]}" > "$run/logs/${arm}_${task}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
done
printf '%s\n' "$failed" > "$run/probe.exit"
exit "$failed"

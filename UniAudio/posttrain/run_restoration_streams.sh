#!/usr/bin/env bash
set -euo pipefail
root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_reca_streams.* && -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
prior="$root/posttrain/t2a_restoration_aux_v1"
pooled="$root/posttrain/lora_audio_v1"
restore="$root/posttrain/restoration_edit_matrix_v1"
shared="$root/baselines/base_v1_10s/source_v1"
manifest="$pooled/full_manifest.jsonl"
target_tokens="$(cat "$pooled/scratch.path")/full_tokens"
source_tokens="$(cat "$restore/scratch.path")/source_tokens"
py="$root/venv/bin/python"
export PYTHONPATH="$source_dir:$shared" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$source_dir"
exec 9>"$run/matrix.lock"
flock -n 9
sha256sum --check source.sha256
test -s "$prior/TRAINING_COMPLETE"
test -s "$restore/SOURCE_TOKENS_READY"
"$py" "$source_dir/verify_restoration_streams.py" cache "$prior" "$restore" "$manifest" "$target_tokens" "$source_tokens"
mapfile -t cards < "$prior/devices"
(( ${#cards[@]} == 4 ))
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]}")
printf '%s\n' "${cards[@]}" > "$run/devices"

wait_for_cards() {
    while true; do
        mapfile -t free < <(nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '$2 ~ /V100/ && $3+0<64 && $4+0<10 {print $1}')
        if [[ -z "$(comm -23 <(printf '%s\n' "${cards[@]}" | sort) <(printf '%s\n' "${free[@]}" | sort))" ]]; then
            return
        fi
        sleep 15
    done
}

train() {
    local stage=$1 stream=$2 stop=$3
    wait_for_cards
    local out="$run/$stage/$stream" ckpt="$scratch/$stage/$stream"
    mkdir -p "$out" "$ckpt"
    printf '%s %s %s stop=%s GPU %s\n' "$(date -Is)" "$stage" "$stream" "$stop" "$CUDA_VISIBLE_DEVICES"
    "$py" -m torch.distributed.run --standalone --nproc_per_node=4 "$source_dir/full_generation_train.py" \
        --arm t2a_restore_aux --source-stream "$stream" --stop-after "$stop" \
        --upstream "$root/upstream" --weights "$root/weights/29690cd_ep3" \
        --manifest "$manifest" --tokens "$target_tokens" --source-manifest "$restore/source_manifest.jsonl" \
        --source-tokens "$source_tokens" --reca-prompt-bank "$source_dir/restoration_prompts.py" \
        --out "$out" --checkpoints "$ckpt" --checkpoint-every 64 \
        --tta-pair-receipt "$prior/tta_batches.json" >> "$out/train.log" 2>&1
}

for stream in reason reconstruction; do
    train smoke "$stream" 1
    train smoke "$stream" 2
done
"$py" "$source_dir/verify_restoration_streams.py" smoke "$prior" "$run/smoke"
date -Is > "$run/SMOKE_VERIFIED"
for stream in reason reconstruction; do
    dir="$scratch/smoke/$stream"
    name=$(cat "$dir/LATEST")
    [[ "$name" =~ ^step_0002-[a-f0-9]{8}$ ]]
    cp "$dir/$name/COMMITTED.json" "$run/smoke/$stream/COMMITTED.json"
    rm -- "$dir/$name/"rank0{0,1,2,3}.pt
done

for stream in reason reconstruction; do
    train formal "$stream" 256
done
"$py" "$source_dir/verify_restoration_streams.py" formal "$prior" "$run/formal"
date -Is > "$run/TRAINING_COMPLETE"
mkdir -p "$scratch/export"
for stream in reason reconstruction; do
    dir="$scratch/formal/$stream"
    "$py" "$source_dir/export_generation.py" --shards "$dir/$(cat "$dir/LATEST")" \
        --weights "$root/weights/29690cd_ep3" --out "$scratch/export/$stream"
    cp "$scratch/export/$stream/receipt.json" "$run/formal/$stream/export.json"
done
date -Is > "$run/EXPORTS_READY"

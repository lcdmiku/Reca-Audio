#!/usr/bin/env bash
set -euo pipefail

root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_restoration.* && -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
pooled="$root/posttrain/lora_audio_v1"
shared="$root/baselines/base_v1_10s/source_v1"
target_tokens="$(cat "$pooled/scratch.path")/full_tokens"
py="$root/venv/bin/python"
export PYTHONPATH="$source_dir:$shared" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

exec 9>"$run/matrix.lock"
flock -w 30 9
sha256sum --check "$source_dir/source.sha256"
while ! test -s "$run/SOURCE_TOKENS_READY"; do
    state=$(ps -p "$(cat "$run/prepare.pid")" -o stat= || true)
    if [[ -z "$state" || "$state" == Z* ]]; then
        printf 'Source Codec preparation stopped before completion\n' >&2
        exit 1
    fi
    sleep 15
done

for arm in restore_reconstruction restore_both; do
    mkdir -p "$run/$arm" "$scratch/$arm"
    if test -s "$run/$arm/result.json"; then
        test -s "$scratch/$arm/$(cat "$scratch/$arm/LATEST")/COMMITTED.json"
        continue
    fi
    world=0
    if test -s "$run/world_size"; then
        world=$(cat "$run/world_size")
        [[ "$world" == 1 || "$world" == 4 ]]
    fi
    while true; do
        mapfile -t gpus < <(nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '$2 ~ /V100/ && $3+0 < 64 && $4+0 < 10 {print $1}')
        if (( world == 0 && ${#gpus[@]} > 0 )); then
            world=1
            if (( ${#gpus[@]} >= 4 )); then world=4; fi
            printf '%s\n' "$world" > "$run/world_size"
        fi
        if (( world > 0 && ${#gpus[@]} >= world )); then break; fi
        printf '%s waiting for idle V100 GPUs for %s\n' "$(date -Is)" "$arm"
        sleep 30
    done
    export CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${gpus[*]:0:world}")
    printf '%s arm=%s CUDA_VISIBLE_DEVICES=%s\n' "$(date -Is)" "$arm" "$CUDA_VISIBLE_DEVICES"
    "$py" -m torch.distributed.run --standalone --nproc_per_node="$world" "$source_dir/full_generation_train.py" \
        --arm "$arm" --upstream "$root/upstream" --weights "$root/weights/29690cd_ep3" \
        --manifest "$pooled/full_manifest.jsonl" --tokens "$target_tokens" \
        --source-manifest "$run/source_manifest.jsonl" --source-tokens "$scratch/source_tokens" \
        --reca-prompt-bank "$source_dir/restoration_prompts.py" --out "$run/$arm" \
        --checkpoints "$scratch/$arm" --checkpoint-every 64 >> "$run/$arm/train.log" 2>&1
    test -s "$run/$arm/result.json"
done
date -Is > "$run/TRAINING_COMPLETE"

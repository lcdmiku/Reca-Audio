#!/usr/bin/env bash
set -euo pipefail
root=${1:?provide the UniAudio directory}
run=${2:?provide the smoke run directory}
scratch=$(cat "$run/scratch.path")
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
py="$root/venv/bin/python"
[[ "$scratch" == /dev/shm/uniaudio_mmae.* && -O "$scratch" ]]

await_stage() {
    local stage=$1 artifact=$2 state
    for ((i=0;i<240;i++)); do
        if [[ -s "$artifact" ]]; then return; fi
        state=$(ps -o stat= -p "$(cat "$run/$stage.pid")" || true)
        if [[ -z "$state" || "$state" == Z* ]]; then
            printf '%s exited before scoring. Inspect %s\n' "$stage" "$run/$stage.log" >&2
            return 1
        fi
        sleep 15
    done
    printf '%s exceeded the smoke readiness deadline\n' "$stage" >&2
    return 1
}

await_stage editor "$run/EDITOR_COMPLETE"
if [[ ! -e "$run/media.tar.gz" ]]; then
    # Only carry this run's short waveforms, tokens and diagnostics out of volatile storage.
    archive="$scratch/media.tar.gz"
    tar -C "$scratch" -czf "$archive" dataset editor_output score_audio source_codec
    archive_bytes=$(stat --format=%s -- "$archive")
    home_bytes=$(du -sx --block-size=1 -- "$HOME" | cut -f1)
    if (( home_bytes + archive_bytes <= 400 * 1024 * 1024 * 1024 )); then
        cp -- "$archive" "$run/media.tar.gz"
        (cd -- "$run" && sha256sum media.tar.gz > media.tar.gz.sha256)
    else
        printf 'Media archive remains at %s to respect the 400 GiB home limit\n' "$archive"
    fi
fi

receipt="$run/judge_interface/summary.json"
await_stage judge_interface "$receipt"
test -s "$scratch/qwen3_omni/COMPLETE"
mapfile -t devices < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0<64 && $3+0<20 {print $1}')
(( ${#devices[@]}>=3 ))
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${devices[*]}")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf 'FP16 MMAE smoke judge GPUs %s\n' "$CUDA_VISIBLE_DEVICES"
"$py" "$source_dir/run_judge.py" --checkpoint "$scratch/qwen3_omni" --official "$scratch/official" \
    --meta "$run/data/judge_meta.json" --audio-root "$scratch/dataset" --predictions "$run/predictions" \
    --out "$run/judge_20" --preflight-report "$receipt" --batch 8 --concurrency 8 --timeout 1800
PYTHONPATH="$root/baselines/base_v1_10s/source_v1" "$py" "$source_dir/summarize_smoke.py" \
    --run "$run" --judge "$run/judge_20" --out "$run/smoke_results.json"

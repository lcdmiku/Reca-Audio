#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

phase="${1:-}"
if [[ "$phase" != smoke && "$phase" != formal ]]; then
    echo "Usage: bash $0 smoke|formal" >&2
    exit 2
fi
root="${COMPRESSION_OUT:-runs/Benchmark/output/AudioEdit_compression_mechanism_v1}"
entry=runs/Benchmark/AudioEdit/evaluate_compression_mechanism.py
python="${PYTHON_BIN:-$HOME/miniconda3/envs/audio-omni/bin/python}"
read -r -a pairs <<<"${GPU_PAIRS:-1,2 3,4 5,6}"
export PYTHONPATH="$PWD/Audio-Omni:$PWD/src:$PWD/runs/Benchmark${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export QWEN_OMNI_MODEL_PATH="${QWEN_OMNI_MODEL_PATH:-$(find "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-Omni-3B/snapshots" -mindepth 1 -maxdepth 1 -type d -print -quit)}"
export CLAP_CKPT="${CLAP_CKPT:-$HOME/.cache/laion_clap/630k-audioset-best.pt}"
test -d "$QWEN_OMNI_MODEL_PATH"

check_pair() {
    local pair="$1" gpu used
    [[ "$pair" =~ ^[0-7],[0-7]$ && ${pair%,*} != "${pair#*,}" ]]
    for gpu in "${pair%,*}" "${pair#*,}"; do
        used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)"
        if (( used > 128 )); then
            echo "GPU $gpu occupied: $used MiB" >&2
            return 1
        fi
    done
}

reserve=$((2 * 1024 * 1024))
kib="$(du -sk "$HOME" | cut -f1)"
free="$(df -Pk runs/Benchmark/output | awk 'NR==2 {print $4}')"
test "$((kib + reserve))" -lt "$((400 * 1024 * 1024))"
test "$free" -gt "$reserve"
test ! -e "$root/COMPLETE"
mkdir -p "$root"
exec 9>"$root/.run.lock"
flock -n 9

if [[ ! -s "$root/calibration.json" ]]; then
    check_pair "${pairs[0]}"
    CUDA_VISIBLE_DEVICES="${pairs[0]}" "$python" -u "$entry" calibrate --out "$root" >>"$root/calibration.log" 2>&1
fi
if [[ ! -s "$root/condition_checks.json" ]]; then
    check_pair "${pairs[0]}"
    CUDA_VISIBLE_DEVICES="${pairs[0]}" "$python" -u "$entry" smoke --out "$root" >>"$root/smoke.log" 2>&1
fi
if [[ "$phase" == smoke ]]; then
    exit 0
fi

test -s "$CLAP_CKPT"
test "${#pairs[@]}" -eq 3
declare -A assigned=()
pending=()
for shard in 0 1 2; do
    [[ -s "$root/GENERATION_$shard" ]] && continue
    pair="${pairs[shard]}"
    check_pair "$pair"
    for gpu in "${pair%,*}" "${pair#*,}"; do
        if [[ -v assigned[$gpu] ]]; then
            echo "GPU $gpu assigned to multiple inference workers" >&2
            exit 1
        fi
        assigned[$gpu]="$shard"
    done
    pending+=("$shard")
done
pids=()
for shard in "${pending[@]}"; do
    CUDA_VISIBLE_DEVICES="${pairs[shard]}" "$python" -u "$entry" generate --shard "$shard" --out "$root" >>"$root/shard_$shard.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
test "$failed" -eq 0
check_pair "${pairs[0]}"
CUDA_VISIBLE_DEVICES="${pairs[0]}" "$python" -u "$entry" score --out "$root" >>"$root/score.log" 2>&1
test -s "$root/results.json"
test -s "$root/feature_statistics.json"
test -s "$root/analysis.md"
date -Is >"$root/COMPLETE"

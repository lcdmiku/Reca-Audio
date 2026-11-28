#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

root=runs/Benchmark/output/AudioEdit_split_qwen_v1
entry=runs/Benchmark/AudioEdit/evaluate_split_edit.py
python="${PYTHON_BIN:-$HOME/miniconda3/envs/audio-omni/bin/python}"
pairs=("${GPU_L025:-1,2}" "${GPU_L05:-3,4}" "${GPU_L1:-5,6}")
arms=(l025 l05 l1)
export PYTHONPATH="$PWD/Audio-Omni:$PWD/src:$PWD/runs/Benchmark${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export QWEN_OMNI_MODEL_PATH="${QWEN_OMNI_MODEL_PATH:-$(find "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-Omni-3B/snapshots" -mindepth 1 -maxdepth 1 -type d -print -quit)}"
export CLAP_CKPT="${CLAP_CKPT:-$HOME/.cache/laion_clap/630k-audioset-best.pt}"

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

test -d "$QWEN_OMNI_MODEL_PATH"
test -s "$CLAP_CKPT"
reserve=$((3 * 1024 * 1024))
kib="$(du -sk "$HOME" | cut -f1)"
free="$(df -Pk runs/Benchmark/output | awk 'NR==2 {print $4}')"
test "$((kib + reserve))" -lt "$((400 * 1024 * 1024))"
test "$free" -gt "$reserve"
test ! -e "$root/COMPLETE"
mkdir -p "$root"
exec 9>"$root/.run.lock"
flock -n 9

if [[ ! -s "$root/condition_checks.json" ]]; then
    check_pair "${pairs[0]}"
    CUDA_VISIBLE_DEVICES="${pairs[0]}" "$python" -u "$entry" smoke --out "$root" >>"$root/smoke.log" 2>&1
fi
if [[ "${1:-}" == "smoke" ]]; then
    exit 0
fi

declare -A assigned=()
pending=()
for index in "${!arms[@]}"; do
    arm="${arms[index]}"
    [[ -s "$root/GENERATION_$arm" ]] && continue
    pair="${pairs[index]}"
    check_pair "$pair"
    for gpu in "${pair%,*}" "${pair#*,}"; do
        if [[ -v assigned[$gpu] ]]; then
            echo "GPU $gpu assigned to multiple inference workers" >&2
            exit 1
        fi
        assigned[$gpu]="$arm"
    done
    pending+=("$index")
done
pids=()
for index in "${pending[@]}"; do
    arm="${arms[index]}"
    CUDA_VISIBLE_DEVICES="${pairs[index]}" "$python" -u "$entry" generate --arm "$arm" --out "$root" >>"$root/$arm.log" 2>&1 &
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
test -s "$root/analysis.md"
date -Is >"$root/COMPLETE"

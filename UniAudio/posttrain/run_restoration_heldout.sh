#!/usr/bin/env bash
set -euo pipefail

root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_restoration_dev.* && -O "$scratch" ]]
held="$scratch/heldout"
train="$root/posttrain/restoration_edit_matrix_v1/training_source_v2"
src=$(cd -- "$(dirname -- "$0")" && pwd)
shared="$root/baselines/base_v1_10s/source_v1"
cache="$root/diagnostics/crossmodal_dev_v1/cache"
py="$root/venv/bin/python"
export PYTHONPATH="$src:$train:$shared" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

sha256sum --check "$run/heldout_source.sha256"
mkdir "$run/heldout" "$held"
"$py" "$src/diagnose_restoration_heldout.py" prepare --manifest "$cache/full.jsonl" \
    --training "$root/posttrain/lora_audio_v1/full_manifest.jsonl" \
    --out "$run/heldout/source.jsonl" --audio "$held/wav"
common=(--upstream "$root/upstream" --weights "$root/weights/29690cd_ep3" --manifest "$run/heldout/source.jsonl")

free_gpus() {
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2 ~ /V100/ && $3+0<64 && $4+0<10 {print $1}' | sort -rn
}

while true; do
    mapfile -t gpus < <(free_gpus)
    if (( ${#gpus[@]} > 0 )); then break; fi
    sleep 15
done
CUDA_VISIBLE_DEVICES=${gpus[0]} "$py" "$shared/run_base_stage.py" encode --task reconstruction \
    "${common[@]}" --legacy-fairseq --out "$held/encoded" > "$run/heldout/encode.log" 2>&1
arms=(base restore_reconstruction restore_both)
offset=0
while (( offset < 3 )); do
    mapfile -t gpus < <(free_gpus)
    if (( ${#gpus[@]} == 0 )); then sleep 15; continue; fi
    pids=()
    for gpu in "${gpus[@]}"; do
        if (( offset == 3 )); then break; fi
        arm=${arms[offset]}
        args=()
        if [[ "$arm" != base ]]; then args=(--generation "$scratch/$arm/generation_fp32.pt"); fi
        CUDA_VISIBLE_DEVICES=$gpu "$py" "$src/diagnose_restoration_heldout.py" score \
            "${common[@]}" --cache "$cache" --source-tokens "$held/encoded/tokens" \
            --out "$run/heldout/$arm.jsonl" --prompt-bank "$train/restoration_prompts.py" \
            "${args[@]}" > "$run/heldout/$arm.log" 2>&1 &
        pids+=("$!")
        offset=$((offset + 1))
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( failed == 0 ))
done
"$py" "$src/diagnose_restoration_heldout.py" summarize --results "$run/heldout" --out "$run/heldout/summary.json"

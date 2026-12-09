#!/usr/bin/env bash
set -euo pipefail
root=${1:?provide the UniAudio directory}
run=${2:?provide the run directory}
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_mmae.* && -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
shared="$root/baselines/base_v1_10s/source_v1"
py="$root/venv/bin/python"
previous="$root/mmae/sound_single_smoke_v1"
adapters="$root/posttrain/lora_audio_v1"
weights="$root/weights/29690cd_ep3"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$shared:$source_dir"
common=(--run "$run" --scratch "$scratch" --previous "$previous" --weights "$adapters")

await_asset() {
    local marker=$1 max=$2 state
    for ((n=0;n<max;n++)); do
        if [[ -s "$run/$marker" ]]; then return; fi
        state=$(ps -o stat= -p "$(cat "$run/assets.pid")" || true)
        if [[ -z "$state" || "$state" == Z* ]]; then echo 'MMAE assets failed. Inspect assets.log.' >&2; return 1; fi
        sleep 15
    done
    test -s "$run/$marker"
}

free_gpus() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0<64 && $3+0<20 {print $1}'
}

run_part() {
    local arm=$1 index=$2 gpu=$3
    local work="$scratch/editor_output/$arm/shard$index" manifest="$run/data/shard_$index.jsonl"
    export CUDA_VISIBLE_DEVICES="$gpu"
    "$py" "$source_dir/run_editor.py" --arm "$arm" --adapter "$adapters/$arm/after2048.pt" \
        --manifest "$manifest" --upstream "$root/upstream" --weights "$weights" --out "$work/ar" \
        --mode source_instruction --source-tokens "$scratch/source_codec/tokens"
    "$py" "$source_dir/inspect_codec_tokens.py" --manifest "$manifest" --ar "$work/ar" --out "$work/check"
    if [[ -s "$work/check/valid.jsonl" ]]; then
        "$py" "$shared/run_base_stage.py" decode --task reconstruction --manifest "$work/check/valid.jsonl" \
            --upstream "$root/upstream" --weights "$weights" --input-tokens "$work/ar/tokens" \
            --codec-steps 25 --out "$work/decode" --legacy-fairseq || test -s "$work/decode/summary.json"
    else
        mkdir "$work/decode"
        touch "$work/decode/results.jsonl"
    fi
    cat -- "$work/check/invalid.jsonl" >> "$work/decode/results.jsonl"
}

run_group() {
    local first=$1 last=$2 arm part count=0 code=0
    local -a devices pids=()
    mapfile -t devices < <(free_gpus)
    (( ${#devices[@]} > 0 ))
    for arm in reca t2a mix; do
        for ((part=first;part<=last;part++)); do
            run_part "$arm" "$part" "${devices[count % ${#devices[@]}]}" > "$run/logs/${arm}_$part.log" 2>&1 &
            pids+=("$!")
            count=$((count+1))
            if (( ${#pids[@]} == ${#devices[@]} )); then
                for pid in "${pids[@]}"; do wait "$pid" || code=1; done
                (( code == 0 ))
                pids=()
            fi
        done
    done
    for pid in "${pids[@]}"; do wait "$pid" || code=1; done
    (( code == 0 ))
}

await_asset ASSETS_READY 40
"$py" "$source_dir/lora_transfer.py" prepare "${common[@]}"
mkdir "$run/logs"
run_group 0 0
for arm in reca t2a mix; do
    test "$(wc -l < "$scratch/editor_output/$arm/shard0/decode/results.jsonl")" -eq 3
done
printf 'Adapter load and source-conditioned decode validated on the registered first three rows per arm\n' > "$run/SMOKE_READY"
run_group 1 3
"$py" "$source_dir/make_predictions.py" --work "$scratch/editor_output" --editor "$run/data/editor.jsonl" \
    --judge-meta "$run/data/judge_meta.json" --audio-out "$scratch/score_audio" --out "$run/predictions" --modes reca t2a mix
"$py" "$source_dir/lora_transfer.py" verify "${common[@]}"
printf 'Three LoRA arms have explicit results for all 20 IDs\n' > "$run/EDIT_GENERATION_READY"

await_asset QWEN_READY 320
mapfile -t judge_gpus < <(free_gpus)
(( ${#judge_gpus[@]} >= 4 ))
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${judge_gpus[*]:0:7}")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "MMAE Judge GPUs $CUDA_VISIBLE_DEVICES"
"$py" "$source_dir/run_judge.py" --checkpoint "$scratch/qwen3_omni" --official "$scratch/official" \
    --meta "$run/data/judge_meta.json" --audio-root "$scratch/dataset" --predictions "$run/predictions" \
    --preflight-report "$previous/judge_interface/summary.json" --out "$run/judge" \
    --batch 8 --concurrency 8 --timeout 1800 --modes reca t2a mix
"$py" "$source_dir/lora_transfer.py" report "${common[@]}"

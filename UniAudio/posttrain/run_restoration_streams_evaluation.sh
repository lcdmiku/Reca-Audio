#!/usr/bin/env bash
set -euo pipefail
root=$1
train=$2
run=$3
resume=${4:-}
[[ -z "$resume" || "$resume" == --resume-ar ]]
src=$(cd -- "$(dirname -- "$0")" && pwd)
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_reca_streams_eval.* && -O "$scratch" ]]
weights="$root/weights/29690cd_ep3"
base_run="$root/baselines/base_v1_10s"
shared="$base_run/source_v1"
old_tta="$root/posttrain/t2a_restoration_aux_development_v1"
old_tta_tmp=$(cat "$old_tta/scratch.path")
old_edit60="$root/posttrain/t2a_restoration_aux_edit_extension_v1"
old_edit60_tmp=$(cat "$old_edit60/scratch.path")
heldout_run="$root/posttrain/restoration_edit_development_v1"
heldout_tmp=$(cat "$heldout_run/scratch.path")
assets="$root/mmae/lora_transfer_v1"
mmae=$(cat "$assets/scratch.path")
preflight="$root/mmae/sound_single_smoke_v1/judge_interface/summary.json"
cache="$root/diagnostics/crossmodal_dev_v1/cache"
reference="$base_run/manifests/development.ep3.tta/full.jsonl"
heldout="$heldout_run/heldout/source.jsonl"
py="$root/venv/bin/python"
common=(--upstream "$root/upstream" --weights "$weights")
trained=(t2a_restore_reason t2a_restore_reconstruction)
all=(t2a t2a_restore_aux "${trained[@]}")

export PYTHONPATH="$src:$train/source:$old_tta/source:$root/posttrain/lora_audio_v1/source:$assets/source:$shared"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$src"
exec 9>"$run/eval.lock"
flock -n 9
sha256sum --check source.sha256
until test -s "$train/EXPORTS_READY"; do
    state=$(ps -o stat= -p "$(cat "$train/matrix.pid")" || true)
    [[ -n "$state" && "$state" != Z* ]] || { echo "Training or export failed" >&2; exit 1; }
    sleep 20
done
exported=$(cat "$train/scratch.path")

free_gpus() {
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2 ~ /V100/ && $3+0<64 && $4+0<10 {print $1}'
}
wait_cards() {
    mapfile -t cards < <(free_gpus)
    while (( ${#cards[@]} < $1 )); do sleep 20; mapfile -t cards < <(free_gpus); done
}
decode() {
    local work=$1 task=$2 input=$3
    "$py" "$assets/source/inspect_codec_tokens.py" --ar "$work/ar" --manifest "$input" --out "$work/check"
    if test -s "$work/check/valid.jsonl"; then
        "$py" "$shared/run_base_stage.py" decode "${common[@]}" --task "$task" --manifest "$work/check/valid.jsonl" \
            --input-tokens "$work/ar/tokens" --out "$work/decode" --codec-steps 25 --legacy-fairseq ||
            test -s "$work/decode/summary.json"
    else
        mkdir "$work/decode"
        touch "$work/decode/results.jsonl"
    fi
    cat "$work/check/invalid.jsonl" >> "$work/decode/results.jsonl"
}
wait_all() {
    local failed=0
    for pid in "$@"; do wait "$pid" || failed=1; done
    (( failed == 0 ))
}

mkdir -p "$run/logs" "$run/tta"
report="$src/report_restoration_streams_evaluation.py"
if [[ -z "$resume" ]]; then
    "$py" "$report" prepare "$run" "$scratch" "$reference" "$old_tta" "$old_edit60" \
        "$mmae/source_codec/tokens" "$old_edit60_tmp/codec/tokens"
    for arm in t2a t2a_restore_aux; do
        mkdir "$run/tta/$arm"
        cp "$old_tta/tta/$arm/"{ar,decode,teacher}.jsonl "$run/tta/$arm/"
    done
fi
ar_options=()
if [[ -n "$resume" ]]; then ar_options=("$resume"); fi

part() (
    arm=$1 stream=$2 shard=$3
    export CUDA_VISIBLE_DEVICES=$4
    work="$scratch/work/$arm/$shard"
    "$py" "$src/full_generation_development.py" "${common[@]}" --arm "$arm" \
        --generation "$exported/export/$stream/generation_fp32.pt" \
        --tta "$run/data/tta$shard.jsonl" --edit "$run/data/edit$shard.jsonl" \
        --codec-cache "$cache" --source-tokens "$scratch/source_tokens" --out "$work" "${ar_options[@]}"
    decode "$work/tta" TTA "$run/data/tta$shard.jsonl"
    decode "$work/edit" reconstruction "$run/data/edit$shard.jsonl"
)

wait_cards 4
part "${trained[0]}" reason 0 "${cards[0]}" > "$run/logs/tta_edit_reason_0.log" 2>&1 & p0=$!
part "${trained[1]}" reconstruction 0 "${cards[1]}" > "$run/logs/tta_edit_reconstruction_0.log" 2>&1 & p1=$!
part "${trained[0]}" reason 1 "${cards[2]}" > "$run/logs/tta_edit_reason_1.log" 2>&1 & p2=$!
part "${trained[1]}" reconstruction 1 "${cards[3]}" > "$run/logs/tta_edit_reconstruction_1.log" 2>&1 & p3=$!
wait_all "$p0" "$p1" "$p2" "$p3"
for arm in "${trained[@]}"; do
    a="$scratch/work/$arm/0"
    b="$scratch/work/$arm/1"
    mkdir "$run/tta/$arm"
    cat "$a/tta/ar/results.jsonl" "$b/tta/ar/results.jsonl" > "$run/tta/$arm/ar.jsonl"
    cat "$a/tta/decode/results.jsonl" "$b/tta/decode/results.jsonl" > "$run/tta/$arm/decode.jsonl"
    cat "$a/teacher.jsonl" "$b/teacher.jsonl" > "$run/tta/$arm/teacher.jsonl"
done
"$py" "$report" split_edit "$run" "$scratch"
for size in 20 60; do
    mkdir "$run/edit$size"
    "$py" "$src/make_predictions.py" --work "$scratch/cohort$size" --editor "$run/data/edit$size/editor.jsonl" \
        --judge-meta "$run/data/edit$size/judge_meta.json" --audio-out "$scratch/scored$size" \
        --out "$run/edit$size/predictions" --modes "${trained[@]}"
done
date -Is > "$run/GENERATION_COMPLETE"

"$py" "$old_tta/source/report_lora_dev.py" prepare --eval "$run/tta" --manifest "$reference" --arms "${all[@]}"
wait_cards 1
for arm in "${all[@]}"; do
    if [[ "$arm" == t2a || "$arm" == t2a_restore_aux ]] &&
        cmp -s "$run/tta/common_manifest.jsonl" "$old_tta/tta/common_manifest.jsonl"; then
        cp "$old_tta/tta/$arm/metrics.json" "$run/tta/$arm/metrics.json"
        continue
    fi
    scorer="$root/scorers"
    CUDA_VISIBLE_DEVICES="${cards[0]}" PYTHONPATH="$shared:$scorer/passt_deps:$scorer/passt" \
        "$py" "$shared/score_generation.py" --repo "$(dirname -- "$root")" --out "$run/tta/$arm/metrics.json" \
        --manifest "$run/tta/common_manifest.jsonl" --results "$run/tta/$arm/common_decoded.jsonl" \
        --scratch-dir "$scratch" --clap-checkpoint "$HOME/.cache/laion_clap/630k-audioset-best.pt" \
        --stability-repo "$scorer/stable-audio-metrics" --frechet-backend cnn14 > "$run/logs/tta_$arm.log" 2>&1
done
"$py" "$report" tta "$run"
date -Is > "$run/TTA_COMPLETE"

held() (
    arm=$1 generation=$2
    export CUDA_VISIBLE_DEVICES=$3
    work="$scratch/heldout/$arm"
    "$py" "$src/evaluate_restoration_streams.py" "${common[@]}" --manifest "$heldout" --cache "$cache" \
        --source-tokens "$heldout_tmp/heldout/encoded/tokens" --prompt-bank "$train/source/restoration_prompts.py" \
        --generation "$generation" --out "$work"
    for condition in both reason reconstruction; do
        decode "$work/$condition" reconstruction "$heldout"
    done
)
wait_cards 4
held t2a "$old_tta_tmp/t2a/generation_fp32.pt" "${cards[0]}" > "$run/logs/heldout_t2a.log" 2>&1 & p0=$!
held t2a_restore_aux "$old_tta_tmp/t2a_restore_aux/generation_fp32.pt" "${cards[1]}" > "$run/logs/heldout_aux.log" 2>&1 & p1=$!
held "${trained[0]}" "$exported/export/reason/generation_fp32.pt" "${cards[2]}" > "$run/logs/heldout_reason.log" 2>&1 & p2=$!
held "${trained[1]}" "$exported/export/reconstruction/generation_fp32.pt" "${cards[3]}" > "$run/logs/heldout_reconstruction.log" 2>&1 & p3=$!
wait_all "$p0" "$p1" "$p2" "$p3"
"$py" "$report" heldout "$run" "$scratch" "$cache/full.jsonl" "$heldout"
date -Is > "$run/HELDOUT_COMPLETE"

wait_cards 4
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]:0:7}")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for size in 20 60; do
    if (( size == 20 )); then
        history="$old_tta" dataset="$mmae/dataset"
    else
        history="$old_edit60" dataset="$old_edit60_tmp/dataset"
    fi
    folder="$run/edit$size"
    "$py" "$src/run_judge.py" --checkpoint "$mmae/qwen3_omni" --official "$mmae/official" \
        --meta "$run/data/edit$size/judge_meta.json" --audio-root "$dataset" --predictions "$folder/predictions" \
        --preflight-report "$preflight" --out "$folder/judge" --limit "$size" --batch 8 --concurrency 8 \
        --timeout 1800 --modes "${trained[@]}" > "$run/logs/judge$size.log" 2>&1
    "$py" "$report" edit "$run" "$history" "$size"
    date -Is > "$folder/COMPLETE"
done
date -Is > "$run/EVALUATION_COMPLETE"

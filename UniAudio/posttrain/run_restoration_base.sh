#!/usr/bin/env bash
set -euo pipefail

root=$1
out=$2
source=$(cd -- "$(dirname -- "$0")" && pwd)
current="$root/posttrain/t2a_restoration_streams_eval_v1"
train="$root/posttrain/t2a_restoration_streams_v1"
prior="$root/posttrain/t2a_restoration_aux_development_v1"
old60="$root/posttrain/t2a_restoration_aux_edit_extension_v1"
old60_tmp=$(cat "$old60/scratch.path")
old_mmae="$root/mmae/sound_single_smoke_v1"
assets="$root/mmae/lora_transfer_v1"
mmae=$(cat "$assets/scratch.path")
prior_scratch=$(cat "$current/scratch.path")
heldout="$root/posttrain/restoration_edit_development_v1"
heldout_tmp=$(cat "$heldout/scratch.path")
base_run="$root/baselines/base_v1_10s"
shared="$base_run/source_v1"
cache="$root/diagnostics/crossmodal_dev_v1/cache"
py="$root/venv/bin/python"
report="$source/report_restoration_base.py"
weights="$root/weights/29690cd_ep3"
common=(--upstream "$root/upstream" --weights "$weights")
export PYTHONPATH="$source:$current/source:$train/source:$prior/source:$root/posttrain/lora_audio_v1/source:$assets/source:$old_mmae/source_v1:$shared"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

exec 9>"$out/evaluation.lock"
flock -n 9
(cd "$source" && sha256sum --check source.sha256)
test -s "$current/EVALUATION_COMPLETE"
test "$(git -C "$root/upstream" rev-parse HEAD)" = dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c
mkdir "$out/logs"
scratch=$(mktemp -d /dev/shm/uniaudio_reca_streams_base.XXXXXXXX)
printf '%s\n' "$scratch" > "$out/scratch.path"

"$py" "$report" tta "$prior" "$current" "$out"
"$py" "$report" edit 20 "$prior" "$current" "$old_mmae" judge_20 "$out"
date -Is > "$out/HISTORY_COMPLETE"

wait_cards() {
    while :; do
        mapfile -t cards < <(nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '$2 ~ /V100/ && $3+0<64 && $4+0<10 {print $1}')
        (( ${#cards[@]} >= $1 )) && return
        sleep 30
    done
}

decode() {
    local work=$1 input=$2
    "$py" "$assets/source/inspect_codec_tokens.py" --manifest "$input" --ar "$work/ar" --out "$work/check"
    if test -s "$work/check/valid.jsonl"; then
        "$py" "$shared/run_base_stage.py" decode "${common[@]}" --task reconstruction --manifest "$work/check/valid.jsonl" \
            --input-tokens "$work/ar/tokens" --out "$work/decode" --codec-steps 25 --legacy-fairseq ||
            test -s "$work/decode/summary.json"
    else
        mkdir "$work/decode"
        touch "$work/decode/results.jsonl"
    fi
    cat "$work/check/invalid.jsonl" >> "$work/decode/results.jsonl"
}

editor="$current/data/edit60/editor.jsonl"
meta="$current/data/edit60/judge_meta.json"
mode=source_instruction
mkdir "$scratch/heldout" "$out/shards"
for arm in t2a t2a_restore_aux t2a_restore_reason t2a_restore_reconstruction; do
    ln -s "$prior_scratch/heldout/$arm" "$scratch/heldout/$arm"
done
"$py" - "$editor" "$out/shards" <<'PY'
from pathlib import Path
import sys

manifest, shards = map(Path, sys.argv[1:])
rows = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
assert len(rows) == 60
for i in range(2):
    (shards / f"{i}.jsonl").write_text("".join(rows[i::2]), encoding="utf-8")
PY

restore() (
    export CUDA_VISIBLE_DEVICES=$1
    "$py" "$source/evaluate_restoration_streams.py" "${common[@]}" --manifest "$heldout/heldout/source.jsonl" \
        --cache "$cache" --source-tokens "$heldout_tmp/heldout/encoded/tokens" \
        --prompt-bank "$train/source/restoration_prompts.py" --out "$scratch/heldout/base"
    for condition in both reason reconstruction; do
        decode "$scratch/heldout/base/$condition" "$heldout/heldout/source.jsonl"
    done
    "$py" "$report" heldout "$out" "$scratch" "$cache/full.jsonl" "$heldout/heldout/source.jsonl"
    date -Is > "$out/HELDOUT_COMPLETE"
)

edit_part() (
    export CUDA_VISIBLE_DEVICES=$2
    work="$scratch/edit/$mode/shard$1"
    input="$out/shards/$1.jsonl"
    "$py" "$prior/source/full_generation_inference_smoke.py" "${common[@]}" --task edit \
        --manifest "$input" --source-tokens "$prior_scratch/source_tokens" --out "$work/ar"
    decode "$work" "$input"
)

wait_cards 3
edit_part 0 "${cards[0]}" > "$out/logs/edit.0.log" 2>&1 & p0=$!
edit_part 1 "${cards[1]}" > "$out/logs/edit.1.log" 2>&1 & p1=$!
restore "${cards[2]}" > "$out/logs/heldout.log" 2>&1 & p2=$!
failed=0
for pid in "$p0" "$p1"; do wait "$pid" || failed=1; done
(( failed == 0 ))
"$py" "$current/source/make_predictions.py" --work "$scratch/edit" --editor "$editor" --judge-meta "$meta" \
    --audio-out "$scratch/scored" --out "$out/predictions" --modes "$mode"
date -Is > "$out/GENERATION_COMPLETE"

wait_cards 7
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]:0:7}")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$py" "$current/source/run_judge.py" --checkpoint "$mmae/qwen3_omni" --official "$mmae/official" \
    --meta "$meta" --audio-root "$old60_tmp/dataset" --predictions "$out/predictions" \
    --preflight-report "$old_mmae/judge_interface/summary.json" --out "$out/judge" --limit 60 \
    --batch 8 --concurrency 8 --timeout 1800 --modes "$mode" > "$out/logs/judge60.log" 2>&1
"$py" "$report" edit 60 "$old60" "$current" "$out" judge "$out"

remove="$scratch/remove"
mkdir -p "$remove"/{Base,A,B,C,D}
ln -s "$editor" "$meta" "$source/remove_rubrics.csv" "$remove/"
for row in "Base:$out:$mode" "A:$old60:t2a" "B:$old60:t2a_restore_aux" \
           "C:$current/edit60:t2a_restore_reason" "D:$current/edit60:t2a_restore_reconstruction"; do
    IFS=: read -r arm folder label <<< "$row"
    ln -s "$folder/judge/$label/results.jsonl" "$folder/predictions/${label}_media.json" "$remove/$arm/"
done
"$py" "$report" remove "$remove" "$out"
date -Is > "$out/EDIT60_COMPLETE"
wait "$p2"
date -Is > "$out/EVALUATION_COMPLETE"

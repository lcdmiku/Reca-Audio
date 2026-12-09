#!/usr/bin/env bash
set -euo pipefail

root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_full_dev.* || "$scratch" == /dev/shm/uniaudio_restoration_dev.* ||
   "$scratch" == /dev/shm/uniaudio_t2a_aux_dev.* ]]
[[ -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
train="$root/posttrain/full_generation_matrix_v1"
baseline="$root/baselines/base_v1_10s"
shared="$baseline/source_v1"
previous="$root/posttrain/lora_audio_v1"
edit="$root/mmae/lora_transfer_v1"
edit_scratch=$(cat "$edit/scratch.path")
previous_edit="$root/mmae/sound_single_smoke_v1"
reference="$baseline/manifests/development.ep3.tta/full.jsonl"
codec_cache="$root/diagnostics/crossmodal_dev_v1/cache"
py="$root/venv/bin/python"
weights="$root/weights/29690cd_ep3"
train_source="$train/source"
edit_tools="$edit/source"
models=(reca t2a mix)
edit_report_args=()
mode=${3:-full}
if [[ "$mode" == restoration ]]; then
    train="$root/posttrain/restoration_edit_matrix_v1"
    train_source="$train/training_source_v2"
    edit_tools="$source_dir"
    models=(restore_reconstruction restore_both)
    edit_report_args=(--arms "${models[@]}")
elif [[ "$mode" == t2a_restoration_aux ]]; then
    train="$root/posttrain/t2a_restoration_aux_v1"
    train_source="$train/source"
    edit_tools="$source_dir"
    models=(t2a t2a_restore_aux)
    edit_report_args=(--arms "${models[@]}")
fi
all_models=(base "${models[@]}")
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$source_dir:$train_source:$previous/source:$shared:$edit/source"

exec 9>"$run/development.lock"
flock -n 9
sha256sum --check "$run/source.sha256"
mkdir -p "$run/data" "$run/logs" "$run/tta/base" "$scratch/editor_output"
cp "$edit/data/editor.jsonl" "$edit/data/judge_meta.json" "$run/data/"
cp "$previous/development/base/"{ar.jsonl,decode.jsonl,teacher.jsonl,ar_protocol_0.json,ar_protocol_1.json} "$run/tta/base/"
"$py" - "$reference" "$run" "$previous/full_manifest.jsonl" <<'PY'
import json
from pathlib import Path
import sys

def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

reference, run, training = map(Path, sys.argv[1:])
text = rows(reference)
edit = rows(run / "data/editor.jsonl")
base = rows(run / "tta/base/ar.jsonl")
trained = rows(training)
assert len(text) == len({r["id"] for r in text}) == 100
assert len(edit) == len({r["id"] for r in edit}) == 20
assert {r["id"] for r in text} == {r["id"] for r in base}
assert not {r["audio_sha256"] for r in text + edit} & {r["source_sha256"] for r in trained}
for i in range(2):
    for task, corpus in (("tta", [{k: r[k] for k in ("id", "caption")} for r in text]), ("edit", edit)):
        path = run / f"data/{task}_{i}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in corpus[i::2]), encoding="utf-8")
PY

for ((i=0; i<60; i++)); do
    if test -s "$run/EXPORTS_READY"; then break; fi
    state=$(ps -o stat= -p "$(cat "$run/export.pid")" || true)
    if [[ -z "$state" || "$state" == Z* ]]; then echo "Checkpoint export failed" >&2; exit 1; fi
    sleep 7
done
test -s "$run/EXPORTS_READY"

free_gpus() {
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2 ~ /V100/ && $3+0<64 && $4+0<10 {print $1}'
}

run_part() (
    set -euo pipefail
    arm=$1 part=$2
    export CUDA_VISIBLE_DEVICES="$3"
    work="$scratch/work/$arm/shard$part"
    out="$run/tta/$arm"
    mkdir -p "$out" "$scratch/editor_output/$arm" "$run/edit_protocol/$arm"
    common=(--upstream "$root/upstream" --weights "$weights")
    "$py" "$source_dir/full_generation_development.py" "${common[@]}" --arm "$arm" \
        --generation "$scratch/$arm/generation_fp32.pt" --tta "$run/data/tta_$part.jsonl" \
        --edit "$run/data/edit_$part.jsonl" --source-tokens "$edit_scratch/source_codec/tokens" \
        --codec-cache "$codec_cache" --out "$work"
    for task in tta edit; do
        decode_task=TTA
        if [[ "$task" == edit ]]; then decode_task=reconstruction; fi
        "$py" "$edit/source/inspect_codec_tokens.py" --ar "$work/$task/ar" \
            --manifest "$run/data/${task}_$part.jsonl" --out "$work/$task/check"
        if test -s "$work/$task/check/valid.jsonl"; then
            "$py" "$shared/run_base_stage.py" decode "${common[@]}" --task "$decode_task" \
                --manifest "$work/$task/check/valid.jsonl" --out "$work/$task/decode" \
                --input-tokens "$work/$task/ar/tokens" --codec-steps 25 --legacy-fairseq ||
                test -s "$work/$task/decode/summary.json"
        else
            mkdir "$work/$task/decode"
            touch "$work/$task/decode/results.jsonl"
        fi
        cat "$work/$task/check/invalid.jsonl" >> "$work/$task/decode/results.jsonl"
    done
    ln -s "$work/edit" "$scratch/editor_output/$arm/shard$part"
    cp "$work/tta/ar/results.jsonl" "$out/ar_$part.jsonl"
    cp "$work/tta/decode/results.jsonl" "$out/decode_$part.jsonl"
    cp "$work/teacher.jsonl" "$out/teacher_$part.jsonl"
    cp "$work/protocol.json" "$out/protocol_$part.json"
    cp "$work/summary.json" "$out/summary_$part.json"
    cp "$work/edit/ar/results.jsonl" "$run/edit_protocol/$arm/ar_$part.jsonl"
    cp "$work/edit/decode/results.jsonl" "$run/edit_protocol/$arm/decode_$part.jsonl"
)

arms=("${models[@]}" "${models[@]}")
num_models=${#models[@]}
offset=0
while (( offset < ${#arms[@]} )); do
    mapfile -t devices < <(free_gpus)
    if (( ${#devices[@]} == 0 )); then sleep 15; continue; fi
    pids=()
    for device in "${devices[@]}"; do
        if (( offset == ${#arms[@]} )); then break; fi
        arm=${arms[offset]} part=$((offset / num_models))
        printf '%s %s shard %s GPU %s\n' "$(date -Is)" "$arm" "$part" "$device"
        run_part "$arm" "$part" "$device" > "$run/logs/${arm}_$part.log" 2>&1 &
        pids+=("$!")
        offset=$((offset + 1))
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( failed == 0 ))
done
date -Is > "$run/GENERATION_COMPLETE"

for arm in "${models[@]}"; do
    for kind in ar decode teacher; do
        cat "$run/tta/$arm/${kind}_"{0,1}.jsonl > "$run/tta/$arm/$kind.jsonl"
    done
done
"$py" "$source_dir/report_lora_dev.py" prepare --eval "$run/tta" --manifest "$reference" --arms "${all_models[@]}"
"$py" "$edit_tools/make_predictions.py" --work "$scratch/editor_output" --editor "$run/data/editor.jsonl" \
    --judge-meta "$run/data/judge_meta.json" --audio-out "$scratch/edit_scored" --out "$run/predictions" --modes "${models[@]}"
if [[ "$mode" != full ]]; then
    "$py" "$source_dir/verify_full_generation_development.py" --run "$run" --reference "$reference" \
        --base-edit "$previous_edit/predictions/source_instruction_media.json" --arms "${all_models[@]}" \
        --out "$run/generation_verified.json"
fi

score_tta() (
    set -euo pipefail
    if (( $(wc -l < "$run/tta/common_manifest.jsonl") < 2 )); then
        printf 'Insufficient joint valid audio for paired score\n' > "$run/tta/SCORE_SKIPPED"
        return 0
    fi
    mapfile -t cards < <(free_gpus)
    while (( ${#cards[@]} == 0 )); do sleep 15; mapfile -t cards < <(free_gpus); done
    scorer="$root/scorers"
    export CUDA_VISIBLE_DEVICES="${cards[0]}"
    for arm in "${all_models[@]}"; do
        PYTHONPATH="$shared:$scorer/passt_deps:$scorer/passt" "$py" "$shared/score_generation.py" \
            --repo "$(dirname -- "$root")" --out "$run/tta/$arm/metrics.json" \
            --manifest "$run/tta/common_manifest.jsonl" --results "$run/tta/$arm/common_decoded.jsonl" \
            --scratch-dir "$scratch" --clap-checkpoint "$HOME/.cache/laion_clap/630k-audioset-best.pt" \
            --stability-repo "$scorer/stable-audio-metrics" --frechet-backend cnn14 > "$run/logs/tta_metric_$arm.log" 2>&1
    done
    "$py" "$source_dir/report_lora_dev.py" report --eval "$run/tta" --manifest "$reference" --arms "${all_models[@]}"
)

score_tta
date -Is > "$run/TTA_COMPLETE"
if [[ "$mode" != full ]]; then
    valid=$( "$py" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(sum(x["decoded"] for k,x in r["edit"].items() if k!="base"))' "$run/generation_verified.json" )
    if (( valid == 0 )); then
        echo 'No checkpoint produced a valid edit waveform' > "$run/EDIT_SCORE_SKIPPED"
        date -Is > "$run/EVALUATION_COMPLETE"
        exit 0
    fi
fi
mapfile -t judge_cards < <(free_gpus)
while (( ${#judge_cards[@]} < 4 )); do sleep 30; mapfile -t judge_cards < <(free_gpus); done
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${judge_cards[*]:0:7}")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$py" "$edit_tools/run_judge.py" --checkpoint "$edit_scratch/qwen3_omni" --official "$edit_scratch/official" \
    --meta "$run/data/judge_meta.json" --audio-root "$edit_scratch/dataset" --predictions "$run/predictions" \
    --preflight-report "$previous_edit/judge_interface/summary.json" --out "$run/judge" \
    --batch 8 --concurrency 8 --timeout 1800 --modes "${models[@]}" > "$run/logs/edit_judge.log" 2>&1
"$py" "$edit_tools/lora_transfer.py" report --previous "$previous_edit" --scratch "$scratch" --run "$run" --weights "$train" "${edit_report_args[@]}"
date -Is > "$run/EVALUATION_COMPLETE"

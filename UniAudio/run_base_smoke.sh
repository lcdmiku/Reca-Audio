#!/usr/bin/env bash
# The three model phases run in separate processes to bound GPU peak memory.
set -euo pipefail

root=${1:?provide the UniAudio root directory}
data=${2:?provide the frozen manifest directory}
out=${3:?provide a new smoke output directory}
weights="$root/weights/29690cd_ep3"
upstream="$root/upstream"
py=${UNIAUDIO_PYTHON:-"$root/venv310/bin/python"}
test "$(git -C "$upstream" rev-parse HEAD)" = dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c
test "$(cat "$weights/COMPLETE")" = 29690cd7c4ca26050b8199a17a831f66a9376f54

for name in audiocaps_test musiccaps_test mmau_test_mini codec_vctk codec_audiocaps_validation codec_musiccaps; do
    test "$(wc -l < "$data/smoke_$name.jsonl")" -eq 20
done
test "$(wc -l < "$data/smoke_audiocaps_test_text_only.jsonl")" -eq 20
test "$(wc -l < "$data/smoke_musiccaps_test_text_only.jsonl")" -eq 20

mapfile -t gpus < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0<64 && $3+0<20 {print $1}')
if (( ${#gpus[@]} < 1 )); then printf 'No free V100\n' >&2; exit 1; fi
mkdir -- "$out"
mkdir -- "$out/logs"

worker() {
    local device=$1 stage=$2 name=$3 task=$4 manifest=$5
    shift 5
    if [[ ${UNIAUDIO_LEGACY_FAIRSEQ:-0} == 1 ]]; then
        if [[ "$stage" == infer ]]; then set -- "$@" --ar-only-imports
        else set -- "$@" --legacy-fairseq
        fi
    fi
    local entry=("$root/run_base_stage.py")
    if [[ -n ${UNIAUDIO_STAGE_B64:-} && -n ${UNIAUDIO_DATA_B64:-} ]]; then
        entry=(-c 'import base64, os, sys, types
module = types.ModuleType("prepare_base_data")
sys.modules[module.__name__] = module
exec(compile(base64.b64decode(os.environ["UNIAUDIO_DATA_B64"]), "prepare_base_data.py", "exec"), module.__dict__)
exec(compile(base64.b64decode(os.environ["UNIAUDIO_STAGE_B64"]), "run_base_stage.py", "exec"))')
    fi
    CUDA_VISIBLE_DEVICES="$device" "$py" "${entry[@]}" "$stage" --upstream "$upstream" --weights "$weights" \
        --out "$out/$name" --task "$task" --manifest "$data/$manifest.jsonl" "$@" >"$out/logs/$name.log" 2>&1 &&
        touch "$out/$name/STEP_COMPLETE"
}

wait_batch() {
    local failed=0 pid
    for pid in "$@"; do if ! wait "$pid"; then failed=1; fi; done
    return "$failed"
}

queue() {
    local n=${#batch[@]}
    worker "${gpus[n]}" "$@" &
    batch+=("$!")
    if (( ${#batch[@]} == ${#gpus[@]} )); then
        wait_batch "${batch[@]}" || phase_failed=1
        batch=()
    fi
}

finish() {
    wait_batch "${batch[@]}" || phase_failed=1
    batch=()
    if (( phase_failed )); then
        printf 'Phase failed. See %s/logs.\n' "$out" >&2
        pipeline_failed=1
    fi
    phase_failed=0
}

dependent() {
    local prior=$1
    shift
    if [[ -f "$out/$prior/STEP_COMPLETE" ]]; then
        queue "$@"
    else
        printf 'Blocked %s by %s\n' "$2" "$prior" | tee -a "$out/logs/blocked.log" >&2
        pipeline_failed=1
    fi
}

batch=()
phase_failed=0
pipeline_failed=0
queue encode caps_audio_encode audio_caption smoke_audiocaps_test
queue encode caps_music_encode music_caption smoke_musiccaps_test
queue encode qa_encode audio_understanding smoke_mmau_test_mini
queue encode vctk_encode reconstruction smoke_codec_vctk
queue encode val_encode reconstruction smoke_codec_audiocaps_validation
queue encode music_encode reconstruction smoke_codec_musiccaps
finish

queue infer tta_tokens TTA smoke_audiocaps_test_text_only --prompt 'text-to-audio generation'
queue infer ttm_tokens TTM smoke_musiccaps_test_text_only --prompt 'text-to-music generation'
dependent caps_audio_encode infer caps_audio audio_caption smoke_audiocaps_test --input-tokens "$out/caps_audio_encode/tokens" --prompt 'audio caption'
dependent caps_music_encode infer caps_music music_caption smoke_musiccaps_test --input-tokens "$out/caps_music_encode/tokens" --prompt 'music caption'
dependent qa_encode infer qa audio_understanding smoke_mmau_test_mini --input-tokens "$out/qa_encode/tokens" --prompt "listen the audio. then answer the user's question"
finish

dependent tta_tokens decode tta_audio TTA smoke_audiocaps_test_text_only --input-tokens "$out/tta_tokens/tokens" --codec-steps 25
dependent ttm_tokens decode ttm_audio TTM smoke_musiccaps_test_text_only --input-tokens "$out/ttm_tokens/tokens" --codec-steps 10
dependent vctk_encode decode vctk_reconstruction reconstruction smoke_codec_vctk --input-tokens "$out/vctk_encode/tokens" --codec-steps 10
dependent val_encode decode val_reconstruction reconstruction smoke_codec_audiocaps_validation --input-tokens "$out/val_encode/tokens" --codec-steps 25
dependent music_encode decode music_reconstruction reconstruction smoke_codec_musiccaps --input-tokens "$out/music_encode/tokens" --codec-steps 10
finish

if (( pipeline_failed )); then exit 1; fi
printf 'Completed six manifest checks and all smoke model stages.\n' > "$out/GENERATION_COMPLETE"

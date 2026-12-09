#!/usr/bin/env bash
set -euo pipefail
root=${1:?provide the UniAudio work directory}
run=${2:?provide the run directory}
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_mmae.* && -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
shared="$root/baselines/base_v1_10s/source_v1"
py="$root/venv/bin/python"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$shared:$source_dir"
mapfile -t devices < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F, '$2+0<64 && $3+0<20 {print $1}')
mapfile -t shards < <(find "$run/editor_shards" -maxdepth 1 -name 'shard_*.jsonl' -type f | sort)
(( ${#devices[@]} > 0 && ${#shards[@]} > 0 ))

recover() {
  local i=$1
  local part="$scratch/editor_output/instruction_only/shard$i"
  local checks="$part/codec_input_checks"
  "$py" "$source_dir/inspect_codec_tokens.py" --manifest "${shards[i]}" --ar "$part/ar" --out "$checks"
  if [[ -d "$part/decode" ]]; then mv -- "$part/decode" "$part/decode_initial"; fi
  if [[ -s "$checks/valid.jsonl" ]]; then
    CUDA_VISIBLE_DEVICES="${devices[i % ${#devices[@]}]}" "$py" "$shared/run_base_stage.py" decode --task reconstruction \
      --manifest "$checks/valid.jsonl" --upstream "$root/upstream" --weights "$root/weights/29690cd_ep3" \
      --input-tokens "$part/ar/tokens" --codec-steps 25 --out "$part/decode" --legacy-fairseq || test -s "$part/decode/summary.json"
  else
    mkdir "$part/decode"
    touch "$part/decode/results.jsonl"
  fi
  cat -- "$checks/invalid.jsonl" >> "$part/decode/results.jsonl"
}

pids=()
for ((i=0;i<${#shards[@]};i++)); do
  recover "$i" > "$run/editor_logs/instruction_only_$i.decode_recovery.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == ${#devices[@]} || i+1 == ${#shards[@]} )); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
"$py" "$source_dir/make_predictions.py" --work "$scratch/editor_output" --editor "$run/data/editor.jsonl" \
  --judge-meta "$run/data/judge_meta.json" --audio-out "$scratch/score_audio" --out "$run/predictions"
printf 'editor and controls prepared with isolated codec failures\n' > "$run/EDITOR_COMPLETE"

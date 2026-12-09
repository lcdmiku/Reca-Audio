#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
root=${1:?provide the UniAudio work directory}
run=${2:?provide the run directory}
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_mmae.* && -O "$scratch" ]]
py="$root/venv/bin/python"
shared="$root/baselines/base_v1_10s/source_v1"
manifest="$run/data/editor.jsonl"
weights="$root/weights/29690cd_ep3"
model="$root/upstream"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$shared:$source_dir"

mapfile -t devices < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F, '$2+0<64 && $3+0<20 {print $1}')
count=${#devices[@]}
if (( count>4 )); then count=4; fi
(( count>0 ))
mkdir "$run/editor_logs" "$run/editor_shards" "$scratch/editor_output" "$scratch/score_audio"
cd -- "$root"
"$py" - "$manifest" "$run/editor_shards" "$count" <<'PY'
import json,sys
from pathlib import Path
from prepare_smoke import validate_editor
rows=[json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert len(rows)==20
for row in rows:
    validate_editor(row)
out=Path(sys.argv[2])
count=int(sys.argv[3])
for index in range(count):
    (out/f"shard_{index}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows[index::count]),encoding="utf-8")
PY

CUDA_VISIBLE_DEVICES="${devices[0]}" "$py" "$shared/run_base_stage.py" encode --task reconstruction \
  --manifest "$manifest" --upstream "$model" --weights "$weights" --out "$scratch/source_codec" --legacy-fairseq \
  > "$run/editor_logs/source_encode.log" 2>&1

run_shard() {
  local i=$1 mode=$2
  local out="$scratch/editor_output/$mode/shard$i" shard="$run/editor_shards/shard_$i.jsonl"
  local log="$run/editor_logs/${mode}_$i"
  local extra=()
  if [[ "$mode" == source_instruction ]]; then extra=(--source-tokens "$scratch/source_codec/tokens"); fi
  CUDA_VISIBLE_DEVICES="${devices[i]}" "$py" "$source_dir/run_editor.py" --manifest "$shard" --upstream "$model" \
    --weights "$weights" --out "$out/ar" --mode "$mode" "${extra[@]}" > "$log.ar.log" 2>&1
  (
    checks="$out/codec_input_checks"
    "$py" "$source_dir/inspect_codec_tokens.py" --manifest "$shard" --ar "$out/ar" --out "$checks"
    if [[ -s "$checks/valid.jsonl" ]]; then
      CUDA_VISIBLE_DEVICES="${devices[i]}" "$py" "$shared/run_base_stage.py" decode --task reconstruction \
        --manifest "$checks/valid.jsonl" --upstream "$model" --weights "$weights" --input-tokens "$out/ar/tokens" \
        --codec-steps 25 --out "$out/decode" --legacy-fairseq || test -s "$out/decode/summary.json"
    else
      mkdir "$out/decode"
      touch "$out/decode/results.jsonl"
    fi
    cat -- "$checks/invalid.jsonl" >> "$out/decode/results.jsonl"
  ) > "$log.decode.log" 2>&1
}

for mode in source_instruction instruction_only; do
  pids=()
  for ((i=0;i<count;i++)); do
    run_shard "$i" "$mode" & pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if (( status )); then exit "$status"; fi
done
"$py" "$source_dir/make_predictions.py" --work "$scratch/editor_output" --editor "$manifest" \
  --judge-meta "$run/data/judge_meta.json" --audio-out "$scratch/score_audio" --out "$run/predictions"
printf 'editor and controls prepared\n' > "$run/EDITOR_COMPLETE"

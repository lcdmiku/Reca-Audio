#!/usr/bin/env bash
set -euo pipefail
root=${1:?provide the UniAudio directory}
run=${2:?provide a run directory}
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_lora.* && -O "$scratch" ]]
repo=$(dirname -- "$root")
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
shared="$root/baselines/base_v1_10s/source_v1"
py="$root/venv/bin/python"
weights="$root/weights/29690cd_ep3"
train="$repo/runs/Benchmark/_data/audiocaps/official_train_scale_v1/train_7070.jsonl"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$shared"

for ((n=0;n<90;n++)); do
    test ! -s "$run/smoke_mix/result.json" || break
    state=$(ps -o stat= -p "$(cat "$run/smoke_train.pid")" || true)
    if [[ -z "$state" || "$state" == Z* ]]; then
        printf 'Real-data smoke exited before acceptance\n' >&2
        exit 1
    fi
    sleep 10
done
"$py" - "$run/smoke_mix/result.json" <<'PY'
import json, sys
result=json.load(open(sys.argv[1]))
assert result['exposure']==64 and result['successful_updates']==16 and result['resume_replay_exact']
PY

free_gpus() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0<64 && $3+0<20 {print $1}'
}

encode_shard() {
    local i=$1 first=$((64+496*$1)) last=$((64+496*($1+1)))
    "$py" "$source_dir/prepare_train.py" --train "$train" --repo "$repo" --order "$run/train_order.jsonl" \
        --out "$run/manifest_$i.jsonl" --crops "$scratch/crops_$((i+1))" --start "$first" --end "$last"
    CUDA_VISIBLE_DEVICES="${devices[i % ${#devices[@]}]}" "$py" "$shared/run_base_stage.py" encode --task reconstruction \
        --manifest "$run/manifest_$i.jsonl" --upstream "$root/upstream" --weights "$weights" \
        --out "$scratch/codec_$i" --legacy-fairseq
}

mapfile -t devices < <(free_gpus)
(( ${#devices[@]} > 0 ))
if (( ${#devices[@]} > 4 )); then devices=("${devices[@]:0:4}"); fi
pids=()
for i in 0 1 2 3; do
    encode_shard "$i" > "$run/encode_$i.log" 2>&1 &
    pids+=("$!")
    if (( ${#pids[@]} == ${#devices[@]} || i == 3 )); then
        code=0
        for pid in "${pids[@]}"; do wait "$pid" || code=1; done
        (( code == 0 ))
        pids=()
    fi
done
cat "$run/smoke_manifest.jsonl" "$run"/manifest_{0,1,2,3}.jsonl > "$run/full_manifest.jsonl"
test "$(wc -l < "$run/full_manifest.jsonl")" -eq 2048
mkdir -- "$scratch/full_tokens"
for part in smoke 0 1 2 3; do
    cp -n -- "$scratch/codec_$part/tokens/"*.pt "$scratch/full_tokens/"
done
test "$(find "$scratch/full_tokens" -type f -name '*.pt' | wc -l)" -eq 4096
printf '2048 clips, 4096 token tensors\n' > "$run/FULL_CODEC_READY"

mapfile -t devices < <(free_gpus)
(( ${#devices[@]} > 0 ))
pids=()
i=0
for arm in reca t2a mix; do
    CUDA_VISIBLE_DEVICES="${devices[i % ${#devices[@]}]}" "$py" "$source_dir/train_lora.py" \
        --arm "$arm" --upstream "$root/upstream" --weights "$weights" --order "$run/train_order.jsonl" \
        --manifest "$run/full_manifest.jsonl" --tokens "$scratch/full_tokens" --out "$run/$arm" \
        > "$run/train_$arm.log" 2>&1 &
    pids+=("$!")
    if (( ${#pids[@]} == ${#devices[@]} || i == 2 )); then
        code=0
        for pid in "${pids[@]}"; do wait "$pid" || code=1; done
        (( code == 0 ))
        pids=()
    fi
    i=$((i+1))
done
"$py" - "$run" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); protocols=[]
for arm in ('reca','t2a','mix'):
    result=json.loads((root/arm/'result.json').read_text())
    protocol=json.loads((root/arm/'protocol.json').read_text()); protocol.pop('arm'); protocols.append(protocol)
    assert result['exposure']==2048 and result['successful_updates']==512, result
    assert (root/arm/'after2048.pt').stat().st_size > 0
assert protocols[0]==protocols[1]==protocols[2]
PY
printf 'Three training arms completed 2048 exposures\n' > "$run/MATRIX_TRAIN_READY"

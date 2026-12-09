#!/usr/bin/env bash
set -euo pipefail
root=${1:?provide the UniAudio directory}
run=${2:?provide a run directory}
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_lora.* && -O "$scratch" ]]
repo=$(dirname -- "$root")
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
baseline="$root/baselines/base_v1_10s"
shared="$baseline/source_v1"
py="$root/venv/bin/python"
weights="$root/weights/29690cd_ep3"
manifest="$baseline/manifests/development.ep3.tta/full.jsonl"
dev="$run/development"
codec_cache="$root/diagnostics/crossmodal_dev_v1/cache"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$shared"

for ((n=0;n<180;n++)); do
    test ! -s "$run/MATRIX_TRAIN_READY" || break
    state=$(ps -o stat= -p "$(cat "$run/matrix.pid")" || true)
    if [[ -z "$state" || "$state" == Z* ]]; then echo 'Training matrix exited before acceptance'; exit 1; fi
    sleep 20
done
test -s "$run/MATRIX_TRAIN_READY"

free_gpus() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0<64 && $3+0<20 {print $1}'
}

mapfile -t devices < <(free_gpus)
(( ${#devices[@]} > 0 ))
shards=1
if (( ${#devices[@]} >= 8 )); then shards=2; fi
mkdir "$dev" "$scratch/dev"
"$py" - "$manifest" "$dev" "$shards" "$codec_cache/full.jsonl" <<'PY'
import json,sys
from pathlib import Path
manifest,dev,parts,cache=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4])
rows=[json.loads(line) for line in manifest.read_text().splitlines()]
cached={r['id']:r for r in map(json.loads,cache.read_text().splitlines())}
assert len(rows)==len({r['id'] for r in rows})==100
assert all(row['audio_sha256']==cached[row['id']]['audio_sha256'] for row in rows)
for i in range(parts):
    path=dev/f'text_{i}.jsonl'
    path.write_text(''.join(json.dumps({k:row[k] for k in ('id','caption')},ensure_ascii=False)+'\n' for row in rows[i::parts]),encoding='utf-8')
PY

run_part() {
    local arm=$1 i=$2 gpu=$3
    export CUDA_VISIBLE_DEVICES="$gpu"
    local args=()
    if [[ "$arm" != base ]]; then args=(--adapter "$run/$arm/after2048.pt"); fi
    local work="$scratch/dev/$arm/$i" out="$dev/$arm"
    mkdir -p -- "$out" "$work"
    "$py" "$source_dir/dev_lora.py" --arm "$arm" --mode generate --manifest "$dev/text_$i.jsonl" \
        --upstream "$root/upstream" --weights "$weights" --out "$work/ar" "${args[@]}"
    cp -- "$work/ar/results.jsonl" "$out/ar_$i.jsonl"
    cp -- "$work/ar/protocol.json" "$out/ar_protocol_$i.json"
    "$py" "$shared/run_base_stage.py" decode --task TTA --manifest "$dev/text_$i.jsonl" --out "$work/decode" \
        --upstream "$root/upstream" --weights "$weights" --input-tokens "$work/ar/tokens" --codec-steps 25 \
        --legacy-fairseq || test -s "$work/decode/summary.json"
    cp -- "$work/decode/results.jsonl" "$out/decode_$i.jsonl"
    if (( i == 0 )); then
        "$py" "$source_dir/dev_lora.py" --arm "$arm" --mode teacher --manifest "$manifest" --codec-cache "$codec_cache" \
            --upstream "$root/upstream" --weights "$weights" --out "$out/teacher" "${args[@]}"
        cp -- "$out/teacher/results.jsonl" "$out/teacher.jsonl"
    fi
}

pids=()
number=0
for arm in base reca t2a mix; do
    for ((i=0;i<shards;i++)); do
        run_part "$arm" "$i" "${devices[number % ${#devices[@]}]}" > "$dev/${arm}_${i}.log" 2>&1 &
        pids+=("$!")
        number=$((number+1))
        if (( ${#pids[@]} == ${#devices[@]} || number == 4*shards )); then
            code=0
            for pid in "${pids[@]}"; do wait "$pid" || code=1; done
            (( code == 0 ))
            pids=()
        fi
    done
done
for arm in base reca t2a mix; do
    cat "$dev/$arm"/ar_*.jsonl > "$dev/$arm/ar.jsonl"
    cat "$dev/$arm"/decode_*.jsonl > "$dev/$arm/decode.jsonl"
done
"$py" "$source_dir/report_lora_dev.py" prepare --eval "$dev" --manifest "$manifest"

mapfile -t devices < <(free_gpus)
(( ${#devices[@]} > 0 ))
scorer="$root/scorers"
export PYTHONPATH="$shared:$scorer/passt_deps:$scorer/passt"
for arm in base reca t2a mix; do
    CUDA_VISIBLE_DEVICES="${devices[0]}" "$py" "$shared/score_generation.py" --repo "$repo" \
        --out "$dev/$arm/metrics.json" --manifest "$dev/common_manifest.jsonl" --results "$dev/$arm/common_decoded.jsonl" \
        --scratch-dir "$scratch" --clap-checkpoint "$HOME/.cache/laion_clap/630k-audioset-best.pt" \
        --stability-repo "$scorer/stable-audio-metrics" --frechet-backend cnn14 > "$dev/${arm}_metrics.log" 2>&1
done
"$py" "$source_dir/report_lora_dev.py" report --eval "$dev" --manifest "$manifest"

#!/usr/bin/env bash
set -euo pipefail
root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_t2a_aux_edit.* && -O "$scratch" ]]
source=$(cd -- "$(dirname -- "$0")" && pwd)
first="$root/mmae/sound_single_smoke_v1"
check="$root/mmae/lora_transfer_v1"
assets=$(cat "$check/scratch.path")
prior="$root/posttrain/t2a_restoration_aux_development_v1"
trained="$root/posttrain/t2a_restoration_aux_v1/source"
pooled="$root/posttrain/lora_audio_v1/source"
exports=$(cat "$prior/scratch.path")
shared="$root/baselines/base_v1_10s/source_v1"
py="$root/venv/bin/python"
weights="$root/weights/29690cd_ep3"
manifest="$run/data/editor.jsonl"
arms=(t2a t2a_restore_aux)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$source:$prior/source:$trained:$pooled:$check/source:$first/source:$shared"
cd "$run"
exec 9>"$run/evaluation.lock"
flock -n 9
sha256sum --check uploaded.sha256
sha256sum --check runner.sha256

until test -s "$run/data/selection.json"; do
    stat=$(ps -o stat= -p "$(cat "$run/prepare.pid")" || true)
    [[ -n "$stat" && "$stat" != Z* ]] || { echo "MMAE preparation failed" >&2; exit 1; }
    sleep 10
done

free_gpus() {
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2 ~ /V100/ && $3+0<64 && $4+0<10 {print $1}'
}
mapfile -t cards < <(free_gpus)
while (( ${#cards[@]} < 2 )); do sleep 20; mapfile -t cards < <(free_gpus); done
mkdir -p "$run/logs" "$run/shards"
"$py" - "$run" "$prior" "$exports" <<'PY'
import json
from pathlib import Path
import sys
from run_base_stage import file_sha, jsonl

run, prior, exports = map(Path, sys.argv[1:])
receipt = json.loads((run/"data/selection.json").read_text())
for name, expected in receipt["manifest_hashes"].items():
    assert file_sha(run/"data"/name) == expected
rows = jsonl(run/"data/editor.jsonl")
assert len(rows) == len({r["id"] for r in rows}) == len({r["audio_sha256"] for r in rows}) == receipt["items"]
for r in rows:
    assert file_sha(Path(r["audio"])) == r["audio_sha256"]
for i in range(2):
    (run/f"shards/{i}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows[i::2]),encoding="utf-8")
for arm in ("t2a", "t2a_restore_aux"):
    source = json.loads((prior/f"{arm}_export.json").read_text())
    assert source["update"] == 256 and source["exposure"] == 2048
    assert file_sha(exports/arm/"generation_fp32.pt") == source["export_sha256"]
    (run/f"{arm}_export.json").write_text(json.dumps(source,indent=2)+"\n",encoding="utf-8")
PY

common=(--upstream "$root/upstream" --weights "$weights")
"$py" "$prior/source/full_generation_inference_smoke.py" --help > "$run/logs/editor_interface.log"
if [[ ! -s "$scratch/codec/summary.json" ]]; then
    CUDA_VISIBLE_DEVICES="${cards[0]}" "$py" "$shared/run_base_stage.py" encode "${common[@]}" \
        --task reconstruction --manifest "$manifest" --out "$scratch/codec" --legacy-fairseq \
        > "$run/logs/encode.log" 2>&1
fi
"$py" - "$scratch/codec" "$manifest" <<'PY'
import json
from pathlib import Path
import sys
from paired_metrics import check_coverage, index
from run_base_stage import file_sha, jsonl, key

codec, manifest = map(Path, sys.argv[1:])
protocol = json.loads((codec/"protocol.json").read_text())
assert protocol["stage"] == "encode" and protocol["task"] == "reconstruction"
assert protocol["manifest_sha256"] == file_sha(manifest)
encoded = index(jsonl(codec/"results.jsonl"), "source tokens")
check_coverage(index(jsonl(manifest), "editor"), encoded, "source tokens")
for sample, row in encoded.items():
    assert row["status"] == "ok", row
    for stream in ("reason", "semantic"):
        assert (codec/"tokens"/f"{key(sample)}_{stream}.pt").stat().st_size > 0
print(f"Verified source tokens for {len(encoded)} samples")
PY

part() (
    arm=$1 shard=$2
    export CUDA_VISIBLE_DEVICES="$3"
    out="$scratch/editor/$arm/shard$shard"
    inputs="$run/shards/$shard.jsonl"
    "$py" "$prior/source/full_generation_inference_smoke.py" "${common[@]}" --task edit \
        --manifest "$inputs" --generation "$exports/$arm/generation_fp32.pt" \
        --source-tokens "$scratch/codec/tokens" --out "$out/ar"
    "$py" "$check/source/inspect_codec_tokens.py" --manifest "$inputs" --ar "$out/ar" --out "$out/check"
    if [[ -s "$out/check/valid.jsonl" ]]; then
        "$py" "$shared/run_base_stage.py" decode "${common[@]}" --task reconstruction --manifest "$out/check/valid.jsonl" \
            --input-tokens "$out/ar/tokens" --out "$out/decode" --codec-steps 25 --legacy-fairseq ||
            test -s "$out/decode/summary.json"
    else
        mkdir "$out/decode"
        touch "$out/decode/results.jsonl"
    fi
    cat "$out/check/invalid.jsonl" >> "$out/decode/results.jsonl"
)

for shard in 0 1; do
    mapfile -t cards < <(free_gpus)
    while (( ${#cards[@]} < 2 )); do sleep 20; mapfile -t cards < <(free_gpus); done
    pids=()
    for i in 0 1; do
        arm=${arms[$i]}
        part "$arm" "$shard" "${cards[$i]}" > "$run/logs/$arm.$shard.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( failed == 0 ))
done
"$py" "$prior/source/make_predictions.py" --work "$scratch/editor" --editor "$manifest" \
    --judge-meta "$run/data/judge_meta.json" --audio-out "$scratch/scored" --out "$run/predictions" --modes "${arms[@]}"
date -Is > "$run/GENERATION_COMPLETE"

mapfile -t cards < <(free_gpus)
while (( ${#cards[@]} < 4 )); do sleep 30; mapfile -t cards < <(free_gpus); done
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]:0:7}")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$py" "$source/run_judge.py" --checkpoint "$assets/qwen3_omni" --official "$assets/official" \
    --meta "$run/data/judge_meta.json" --audio-root "$scratch/dataset" --predictions "$run/predictions" \
    --preflight-report "$first/judge_interface/summary.json" --out "$run/judge" --limit "$(wc -l < "$manifest")" \
    --batch 8 --concurrency 8 --timeout 1800 --modes "${arms[@]}" > "$run/logs/edit_judge.log" 2>&1
"$py" "$source/report_edit_extension.py" "$run" "$prior"
date -Is > "$run/EVALUATION_COMPLETE"

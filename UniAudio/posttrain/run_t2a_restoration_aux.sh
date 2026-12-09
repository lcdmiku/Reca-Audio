#!/usr/bin/env bash
set -euo pipefail

root=$1
run=$2
scratch=$(cat "$run/scratch.path")
[[ "$scratch" == /dev/shm/uniaudio_t2a_aux.* && -O "$scratch" ]]
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
pooled="$root/posttrain/lora_audio_v1"
restore="$root/posttrain/restoration_edit_matrix_v1"
shared="$root/baselines/base_v1_10s/source_v1"
manifest="$pooled/full_manifest.jsonl"
target_tokens="$(cat "$pooled/scratch.path")/full_tokens"
source_tokens="$(cat "$restore/scratch.path")/source_tokens"
py="$root/venv/bin/python"
export PYTHONPATH="$source_dir:$shared" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

exec 9>"$run/matrix.lock"
flock -n 9
sha256sum --check "$source_dir/source.sha256"
test -s "$restore/SOURCE_TOKENS_READY"
"$py" - "$manifest" "$target_tokens" "$source_tokens" "$restore" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

manifest, target, source, restore = map(Path, sys.argv[1:])
def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

targets, sources, receipts = map(rows, (manifest, restore/"source_manifest.jsonl", restore/"source_tokens_receipt.jsonl"))
protocol = json.loads((restore/"restore_both/result.json").read_text())["protocol"]
assert len(targets) == len(sources) == len(receipts) == 2048
assert sha(manifest) == protocol["manifest_sha256"]
assert sha(restore/"source_manifest.jsonl") == protocol["source_manifest_sha256"]
digests = {name: hashlib.sha256() for name in ("source", "target")}
for y, x, receipt in zip(targets, sources, receipts, strict=True):
    assert y["id"] == x["id"] == receipt["id"] and y["position"] == x["position"]
    assert y["audio_sha256"] == x["target_audio_sha256"] and x["audio_sha256"] == receipt["audio_sha256"]
    for kind in ("reason", "semantic"):
        name = f"{y['id']}_{kind}.pt"
        v = sha(source/name)
        assert v == receipt[kind]
        digests["source"].update(v.encode("ascii"))
        digests["target"].update(sha(target/name).encode("ascii"))
assert digests["source"].hexdigest() == protocol["source_tokens_sha256"]
assert digests["target"].hexdigest() == protocol["token_files_sha256"]
print("Verified 2048 paired examples and all 8192 cached tensors")
PY

free_gpus() {
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2 ~ /V100/ && $3+0 < 64 && $4+0 < 10 {print $1}'
}

for arm in t2a t2a_restore_aux; do
    mkdir -p "$run/$arm" "$scratch/$arm"
    if test -s "$run/$arm/result.json"; then
        test -s "$scratch/$arm/$(cat "$scratch/$arm/LATEST")/COMMITTED.json"
        continue
    fi
    while true; do
        mapfile -t current < <(free_gpus)
        if ! test -s "$run/devices" && (( ${#current[@]} >= 4 )); then
            printf '%s\n' "${current[@]:0:4}" > "$run/devices"
        fi
        if test -s "$run/devices"; then
            mapfile -t chosen < "$run/devices"
            (( ${#chosen[@]} == 4 ))
            if (( $(comm -23 <(printf '%s\n' "${chosen[@]}" | sort) <(printf '%s\n' "${current[@]}" | sort) | wc -l) == 0 )); then break; fi
        fi
        printf '%s waiting for the common four V100s for %s\n' "$(date -Is)" "$arm"
        sleep 20
    done
    extra=()
    if [[ "$arm" == t2a_restore_aux ]]; then
        extra=(--source-manifest "$restore/source_manifest.jsonl" --source-tokens "$source_tokens")
    fi
    export CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${chosen[*]}")
    printf '%s arm=%s CUDA_VISIBLE_DEVICES=%s\n' "$(date -Is)" "$arm" "$CUDA_VISIBLE_DEVICES"
    "$py" -m torch.distributed.run --standalone --nproc_per_node=4 "$source_dir/full_generation_train.py" \
        --arm "$arm" --upstream "$root/upstream" --weights "$root/weights/29690cd_ep3" \
        --manifest "$manifest" --tokens "$target_tokens" \
        --reca-prompt-bank "$source_dir/restoration_prompts.py" --out "$run/$arm" \
        --checkpoints "$scratch/$arm" --checkpoint-every 64 --tta-pair-receipt "$run/tta_batches.json" \
        "${extra[@]}" >> "$run/$arm/train.log" 2>&1
    test -s "$run/$arm/result.json"
done

"$py" - "$run" <<'PY'
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
arms = ("t2a", "t2a_restore_aux")
protocols, counters, frozen, stats = {}, {}, {}, {}
for arm in arms:
    directory = root / arm
    result = json.loads((directory / "result.json").read_text())
    logs = [json.loads(line[6:]) for line in (directory / "train.log").read_text().splitlines() if line.startswith("Train ")]
    assert len(logs) == result["successful_updates"] == 256
    assert [(r["update"], r["exposure"]) for r in logs] == [(i, i*8) for i in range(1,257)]
    counters[arm] = [(r["tasks"]["t2a"]["reason_tokens"], r["tasks"]["t2a"]["reconstruction_tokens"]) for r in logs]
    protocols[arm] = result["protocol"]
    frozen[arm] = [r["frozen_sha256"] for r in result["ranks"]]
    stats[arm] = dict(t2a_exposures=2048, task_counts=result["protocol"]["task_counts"],
                      updates=len(logs), native_first_update=logs[0]["tasks"]["t2a"],
                      median_unclipped_norm=median(r["gradient_norm_before_clip"] for r in logs),
                      clipped=sum(r["gradient_norm_before_clip"] > 1 for r in logs),
                      final=result["checkpoint"])
left, right = arms
for key in ("base_sha256", "config_sha256", "manifest_sha256", "token_files_sha256", "tta_input_sha256",
            "trainable_counts", "effective_batch", "world_size", "lr", "seed"):
    assert protocols[left][key] == protocols[right][key], key
assert counters[left] == counters[right] and frozen[left] == frozen[right]
assert protocols[right]["restoration_aux_weight"] == .1
for metric in ("reason_nll", "reconstruction_nll"):
    assert isclose(stats[left]["native_first_update"][metric], stats[right]["native_first_update"][metric], abs_tol=1e-5)
with (root/"training_verified.json").open("x", encoding="utf-8") as file:
    json.dump(dict(identical_t2a_batches=True, t2a_input_sha256=protocols[left]["tta_input_sha256"],
                   identical_per_update_t2a_token_counts=True, identical_frozen_parameter_hashes=True,
                   arms=stats), file, indent=2, allow_nan=False)
    file.write("\n")
PY
date -Is > "$run/TRAINING_COMPLETE"

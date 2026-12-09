#!/usr/bin/env bash
# Pin and verify the public Qwen judge in the run's private tmpfs.
set -euo pipefail
umask 077
out=$(realpath -- "${1:?provide the run-specific judge directory}")
[[ "$out" == /dev/shm/uniaudio_mmae.*/qwen3_omni && -O "$out" ]]
cd "$out"
exec 9>.download.lock
flock -n 9
export remote=https://hf-mirror.com/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/26291f793822fb6be9555850f06dfe95f2d7e695

fetch() {
  local name=$1 size digest actual
  [[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]]
  if [[ "$name" == *.safetensors ]]; then
    read -r size digest < <(curl -fsSI --connect-timeout 12 --max-time 30 "$remote/$name" |
      awk 'tolower($1)=="x-linked-size:" {size=$2+0} tolower($1)=="x-linked-etag:" {gsub(/[^0-9a-f]/,"",$2); sha=$2} END {printf "%.0f %s\n",size,sha}')
    [[ "$digest" =~ ^[0-9a-f]{64}$ && "$size" -gt 1000000 ]]
  else
    size=20000000
    digest=""
  fi
  if [[ ! -f "$name" ]]; then
    curl -fLSs --retry 2 --connect-timeout 15 --speed-limit 12000 --speed-time 60 --max-time 2000 \
      --max-filesize "$size" --continue-at - -o "$name.part" "$remote/$name"
    if [[ -n "$digest" ]]; then
      test "$(stat -c %s "$name.part")" = "$size"
      printf '%s  %s\n' "$digest" "$name.part" | sha256sum -c -
    fi
    mv -- "$name.part" "$name"
  fi
  actual=$(sha256sum -- "$name")
  if [[ -n "$digest" ]]; then [[ "${actual%% *}" == "$digest" ]]; fi
  echo "$actual" > "$name.sha256"
  printf 'Published asset verified %s\n' "$name"
}
export -f fetch
for name in config.json generation_config.json chat_template.json merges.txt vocab.json \
  tokenizer_config.json preprocessor_config.json model.safetensors.index.json; do
  fetch "$name"
done
python3 - <<'PY' | xargs -r -P 15 -n 1 bash -ec 'fetch "$1"' _
import json
with open("model.safetensors.index.json") as f:
    names = sorted(set(json.load(f)["weight_map"].values()))
assert len(names) == 15
print(*names, sep="\n")
PY
cat -- *.sha256 > SHA256SUMS
printf '%s\n' 26291f793822fb6be9555850f06dfe95f2d7e695 > COMPLETE

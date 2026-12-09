#!/usr/bin/env bash
# Fetch only the pinned upstream artifacts needed for the first smoke run.
set -euo pipefail
umask 077

root=${1:?provide the output directory}
endpoint=${HF_ENDPOINT:-https://huggingface.co}
revision=29690cd7c4ca26050b8199a17a831f66a9376f54
base="${endpoint%/}/Dongchao/UniAudio2_ckpt/resolve/$revision"
mkdir -p "$root"
exec 9>"$root/.download.lock"
flock -n 9

fetch() {
    local relative=$1 size=${2:-} expected_sha=${3:-} target tmp digest linked
    target="$root/$relative"
    tmp="$target.part"
    mkdir -p "$(dirname "$target")"
    if [[ ! -f "$target" ]]; then
        printf 'Downloading %s\n' "$relative"
        curl --fail --location --silent --show-error --retry 2 --connect-timeout 20 --speed-limit 8192 --speed-time 90 \
            --max-filesize "${size:-1048576}" --continue-at - --dump-header "$target.headers" \
            --output "$tmp" "$base/$relative"
        if [[ -n "$size" && $(stat -c %s "$tmp") != "$size" ]]; then
            printf 'Wrong byte count for %s\n' "$relative" >&2
            return 1
        fi
        if [[ -z "$expected_sha" && -f "$target.headers" ]]; then
            linked=$(awk 'tolower($1)=="x-linked-etag:" {gsub(/[^0-9a-f]/,"",$2); print $2; exit}' "$target.headers")
            if [[ "$linked" =~ ^[a-f0-9]{64}$ ]]; then expected_sha=$linked; fi
        fi
        digest=$(sha256sum -- "$tmp")
        digest=${digest%% *}
        if [[ -n "$expected_sha" && "$digest" != "$expected_sha" ]]; then
            printf 'SHA256 mismatch for %s\n' "$relative" >&2
            return 1
        fi
        mv -- "$tmp" "$target"
        # The HTTP headers can embed short-lived signed CDN URLs.
        rm -f -- "$target.headers"
    else
        if [[ -n "$size" && $(stat -c %s "$target") != "$size" ]]; then
            printf 'Wrong byte count in existing file %s\n' "$relative" >&2
            return 1
        fi
        digest=$(sha256sum -- "$target")
        digest=${digest%% *}
        if [[ -n "$expected_sha" && "$digest" != "$expected_sha" ]]; then
            printf 'SHA256 mismatch in existing file %s\n' "$relative" >&2
            return 1
        fi
    fi
    printf '%s  %s\n' "$digest" "$relative"
    printf '%s  %s\n' "$digest" "$relative" >> "$root/sha256.log"
}

for file in llm_config.yaml model_config.json sqcodec_config.yaml prompt.json \
            whisper-medium/config.json whisper-medium/preprocessor_config.json wavlm/config.json; do
    fetch "$file"
done
fetch wavlm/pytorch_model.bin 377617425 3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51 & p_wavlm=$!
fetch sqcodec.pth 1228804780 a76a33002ed073f2a1e658df16bfa57133beaf3ac2ad51a7018549d3050067fc & p_sq=$!
fetch whisper-medium/model.safetensors 3055544304 62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28 & p_whisper=$!
fetch music_ssl.pt 3957949089 e250df56b035f74c1f66f15133f4c78f664d70fa0b09aa9a752b7871bb58c02f & p_music=$!
fetch ReasoningCodec.checkpoint 15154454704 bbbf67435108466f7f36fd098238372148d5cb8d4e10e615a6ed83da1f1a9f45 & p_codec=$!
fetch llm_ep3.checkpoint 29185291134 & p_llm=$!
failed=0
for pid in "$p_wavlm" "$p_sq" "$p_whisper" "$p_music" "$p_codec" "$p_llm"; do
    if ! wait "$pid"; then failed=1; fi
done
if (( failed )); then exit 1; fi
printf '%s\n' "$revision" > "$root/COMPLETE"

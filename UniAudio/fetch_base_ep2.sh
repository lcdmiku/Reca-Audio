#!/usr/bin/env bash
# Stage the pinned, verified ep2 archive in the task's private tmpfs directory.
set -euo pipefail
umask 077
scratch=$(realpath -- "${1:?provide the scratch directory}")
[[ "$scratch" == /dev/shm/uniaudio_base_ep2.* && -O "$scratch" ]]
cd "$scratch"
exec 9>.ep2.lock
flock -n 9

revision=29690cd7c4ca26050b8199a17a831f66a9376f54
sha=a8c96ddb3acbd3249895169ef7876ae536813580c74b46f1cab122963f0525a2
export total=29185291134 chunk=268435456
export archive=llm_ep2.checkpoint
export url="${HF_ENDPOINT:-https://hf-mirror.com}/Dongchao/UniAudio2_ckpt/resolve/$revision/$archive"
if [[ ! -f "$archive" ]]; then
    mkdir -p parts
    truncate -s "$total" "$archive.part"
    fetch_range() {
        local index=$1 from to bytes path
        from=$((index*chunk))
        to=$((from+chunk-1))
        if ((to>=total)); then to=$((total-1)); fi
        bytes=$((to-from+1))
        printf -v path 'parts/%04d' "$index"
        [[ ! -f "$path.done" ]] || return 0
        curl -fLsS --retry 3 --connect-timeout 15 --max-time 240 --speed-limit 12000 --speed-time 30 \
            --max-filesize "$bytes" -D "$path.headers" -r "$from-$to" -o "$path.bin" "$url"
        test "$(stat -c %s "$path.bin")" = "$bytes"
        grep -Eiq "^Content-Range: bytes $from-$to/$total" "$path.headers"
        dd if="$path.bin" of="$archive.part" bs=4M seek="$from" oflag=seek_bytes conv=notrunc status=none
        touch "$path.done"
        rm -- "$path.headers" "$path.bin"
        printf 'range %d complete\n' "$index"
    }
    export -f fetch_range
    seq 0 "$(((total+chunk-1)/chunk-1))" | xargs -r -P 16 -n 1 bash -ec 'fetch_range "$1"' _
    printf '%s  %s\n' "$sha" "$archive.part" | sha256sum -c -
    mv -- "$archive.part" "$archive"
else
    printf '%s  %s\n' "$sha" "$archive" | sha256sum -c -
fi
printf '%s  %s\n' "$sha" "$archive" > weight.verified

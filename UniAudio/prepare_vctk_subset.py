"""Extract a deterministic VCTK 0.92 mic2 subset via HTTP ranges."""

import argparse
import hashlib
import json
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import requests


ARCHIVE = "https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content"
ARCHIVE_SIZE = 11747302977  # Verified by the official server's Content-Range.
SEED = 260204683


class RangeReader:
    def __init__(self):
        self.session = requests.Session()
        self.position = 0
        self.start = 0
        self.cache = b""

    def seek(self, offset, whence=0):
        start = (0, self.position, ARCHIVE_SIZE)[whence]
        self.position = start + offset
        if self.position < 0:
            raise OSError("Seek before start of archive")
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, length=-1):
        stop = ARCHIVE_SIZE if length < 0 else min(ARCHIVE_SIZE, self.position + length)
        if stop <= self.position:
            return b""
        if not (self.start <= self.position and stop <= self.start + len(self.cache)):
            end = min(ARCHIVE_SIZE, max(stop, self.position + 256 * 1024)) - 1
            interval = f"{self.position}-{end}"
            with self.session.get(ARCHIVE, headers={"Range": f"bytes={interval}"}, stream=True, timeout=(10, 25)) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {interval}/{ARCHIVE_SIZE}":
                    raise OSError(f"Unexpected response for VCTK range {interval}")
                self.cache = response.content
            self.start = self.position
            if len(self.cache) != end - self.start + 1:
                raise OSError(f"Incomplete VCTK range {interval}")
        payload = self.cache[self.position - self.start:stop - self.start]
        self.position = stop
        return payload

    def close(self):
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def open_archive():
    for attempt in range(4):
        remote = RangeReader()
        try:
            return remote, zipfile.ZipFile(remote)
        except (OSError, requests.RequestException, zipfile.BadZipFile):
            remote.close()
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def prepare(output, count):
    remote, source = open_archive()
    with remote, source:
        names = set(source.namelist())
        pairs = []
        for name in names:
            member = PurePosixPath(name)
            if not name.endswith("_mic2.flac") or member.parent.parent.name != "wav48_silence_trimmed":
                continue
            item = member.stem.removesuffix("_mic2")
            speaker = member.parent.name
            if not speaker.startswith("p") or not speaker[1:].isdigit():
                continue
            transcript = str(member.parent.parent.parent / "txt" / speaker / f"{item}.txt")
            if transcript in names:
                pairs.append((name, transcript))
        pairs.sort(key=lambda pair: (hashlib.sha256(f"{SEED}:vctk:{pair[0]}".encode()).hexdigest(), pair[0]))
        if len(pairs) < count:
            raise ValueError(f"Only {len(pairs)} eligible VCTK entries, expected {count}")

    output.mkdir(parents=True, exist_ok=True)
    if (output / "source_audit.json").exists():
        raise FileExistsError(f"VCTK subset already complete: {output}")
    handles = []
    local = threading.local()
    for speaker in {PurePosixPath(audio).parent.name for audio, _ in pairs[:count]}:
        (output / "wav48_silence_trimmed" / speaker).mkdir(parents=True, exist_ok=True)
        (output / "txt" / speaker).mkdir(parents=True, exist_ok=True)

    def extract(pair):
        if not hasattr(local, "source"):
            handle, local.source = open_archive()
            handles.append((handle, local.source))
        result = {}
        for name in pair:
            member = PurePosixPath(name)
            destination = output.joinpath(*member.parts[-3:])
            if destination.is_file():
                payload = destination.read_bytes()
                if zlib.crc32(payload) != local.source.getinfo(name).CRC:
                    raise ValueError(f"VCTK local CRC mismatch: {destination}")
            else:
                for attempt in range(4):
                    try:
                        payload = local.source.read(name)
                        break
                    except (OSError, requests.RequestException):
                        if attempt == 3:
                            raise
                        time.sleep(2 ** attempt)
                with destination.open("xb") as stream:
                    stream.write(payload)
            result[name] = hashlib.sha256(payload).hexdigest()
        return result

    def attempt_pair(pair):
        try:
            return extract(pair), None
        except (OSError, requests.RequestException, zipfile.BadZipFile) as exc:
            return None, {"audio_member": pair[0], "error": f"{type(exc).__name__}: {exc}"}

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            extracted = list(pool.map(attempt_pair, pairs[:count]))
    finally:
        for handle, archive in handles:
            archive.close()
            handle.close()
    checksums = [checksums for checksums, error in extracted if error is None]
    failures = [error for _, error in extracted if error is not None]
    report = dict(archive=ARCHIVE, archive_size=ARCHIVE_SIZE, seed=SEED, mic="mic2", rows=len(checksums),
                  verified_members=checksums, failures=failures)
    audit_name = "download_progress.json" if failures else "source_audit.json"
    (output / audit_name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eligible": len(pairs), "rows": len(checksums), "failed": len(failures), "output": str(output)}))
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    options = parser.parse_args()
    if options.count < 1:
        parser.error("--count must be positive")
    raise SystemExit(prepare(options.out, options.count))

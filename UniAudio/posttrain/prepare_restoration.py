"""Materialize paired low-pass source WAVs for a frozen training manifest."""

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from torchaudio.functional import resample

from run_base_stage import file_sha, jsonl


def write_lowpass(original, source):
    waveform, rate = sf.read(original, dtype="float32", always_2d=True)
    signal = torch.from_numpy(waveform.T.copy())
    main = resample(signal, rate, 16000) if rate != 16000 else signal
    filtered = resample(resample(main, 16000, 4000), 4000, 16000)
    out = resample(filtered, 16000, 24000)
    samples = round(signal.shape[-1] * 24000 / rate)
    out = out[:, :samples]
    if not 0 < out.shape[-1] <= 240000 or not torch.isfinite(out).all():
        raise ValueError(f"Unexpected duration or waveform for {original}")
    sf.write(source, out.T.contiguous().numpy(), 24000, subtype="FLOAT")
    return out.shape[-1]


def prepare(args):
    rows = jsonl(args.target)
    if len(rows) != 2048 or any(row["position"] != i for i, row in enumerate(rows)):
        raise ValueError("Expected the frozen 2,048-item training order")
    args.audio.mkdir(parents=True, exist_ok=False)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    for shard in range(4):
        manifest = args.out / f"part_{shard}.jsonl"
        with manifest.open("x", encoding="utf-8") as stream:
            for row in rows[shard*512:(shard+1)*512]:
                original = Path(row["audio"])
                if file_sha(original) != row["audio_sha256"]:
                    raise ValueError(f"Original target waveform changed for {row['id']}")
                source = args.audio / f"{row['id']}.wav"
                samples = write_lowpass(original, source)
                info = dict(id=row["id"], position=row["position"], audio=str(source), seconds=samples/24000,
                            audio_sha256=file_sha(source), target_audio_sha256=row["audio_sha256"],
                            source_sha256=row["source_sha256"], youtube_id=row["youtube_id"])
                stream.write(json.dumps(info, ensure_ascii=False) + "\n")
        print(f"Prepared {manifest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "audio", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(parser.parse_args())

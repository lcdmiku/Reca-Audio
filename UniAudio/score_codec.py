"""Score paired speech reconstruction with fixed waveform alignment."""

import argparse
import json
import math
import warnings
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from prepare_base_data import file_sha
from score_generation import pair_inputs


def read_mono(path, target_rate):
    audio, rate = sf.read(path, dtype="float64", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {path}")
    divisor = math.gcd(rate, target_rate)
    return resample_poly(audio.mean(axis=1), target_rate // divisor, rate // divisor)


def score_stoi(rows):
    from pystoi import stoi

    for row in rows:
        source = read_mono(row["reference"], 10000)
        decoded = read_mono(row["generated"], 10000)
        common = min(len(source), len(decoded))
        source_aligned = source[:common]
        decoded_aligned = decoded[:common]
        if common < 4096:
            raise ValueError(f"Insufficient aligned speech duration for {row['id']}")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Not enough STFT frames.*", category=RuntimeWarning)
            score = float(stoi(source_aligned, decoded_aligned, 10000, extended=False))
        if not math.isfinite(score):
            raise ValueError(f"STOI has no valid speech score for {row['id']}")
        row.update(stoi=score, reference_seconds=len(source) / 10000, generated_seconds=len(decoded) / 10000,
                   crop_seconds=common / 10000)


def score_pesq(rows, rate, mode, metric):
    from pesq import pesq

    for row in rows:
        source = read_mono(row["reference"], rate)
        decoded = read_mono(row["generated"], rate)
        common = min(len(source), len(decoded))
        value = float(pesq(rate, source[:common], decoded[:common], mode))
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite PESQ for {row['id']}")
        row.update({metric: value}, reference_seconds=len(source) / rate, generated_seconds=len(decoded) / rate,
                   crop_seconds=common / rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "results", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--metric", choices=("stoi", "pesq_wb", "pesq_nb"), default="stoi")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    rows = pair_inputs(args.manifest, args.results)
    if args.metric == "stoi":
        score_stoi(rows)
        backend, rate = "pystoi", 10000
    else:
        band = args.metric.removeprefix("pesq_")
        backend, rate = "pesq", 16000 if band == "wb" else 8000
        score_pesq(rows, rate, band, args.metric)
    report = dict(rows=len(rows), backend=backend, backend_version=version(backend),
                  sr=rate, alignment="mono, start-align, crop both to common end, no external fitted time shift",
                  manifest_sha256=file_sha(args.manifest), generation_sha256=file_sha(args.results), per_item=rows)
    report[args.metric] = fmean(row[args.metric] for row in rows)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

"""Score existing Codec reconstructions and references with Meta AudioBox."""

import argparse
import math
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

from paired_metrics import paired_summary
from prepare_base_data import file_sha, jsonl
from run_base_stage import write_json
from score_generation import pair_inputs


AXES = ("CE", "CU", "PC", "PQ")


def score_side(predictor, pairs, side, batch_size):
    import torchaudio

    results = []
    for offset in range(0, len(pairs), batch_size):
        batch = pairs[offset:offset+batch_size]
        inputs = []
        for row in batch:
            waveform, rate = torchaudio.load(row[side])
            samples = round(row["evaluated_seconds"] * rate)
            inputs.append(dict(path=waveform[:, :samples].mean(dim=0, keepdim=True), sample_rate=rate))
        scores = predictor.forward(inputs)
        if len(scores) != len(batch):
            raise ValueError(f"AudioBox output coverage differs for {side} batch {offset}")
        for row, item in zip(batch, scores, strict=True):
            score = {axis: float(item[axis]) for axis in AXES}
            if not all(math.isfinite(value) for value in score.values()):
                raise ValueError(f"Nonfinite {side} score for {row['id']}")
            results.append(dict(id=row["id"], **score))
    return results


def run(args):
    import soundfile as sf
    import torch
    from audiobox_aesthetics.infer import initialize_predictor

    ckpt_sha = file_sha(args.checkpoint)
    if ckpt_sha != args.sha256:
        raise ValueError("AudioBox weights differ from the pinned asset")
    pairs = pair_inputs(args.manifest, args.results)
    if len(pairs) != args.expected or args.batch_size < 1:
        raise ValueError("Unexpected pair count or batch size")
    for row in pairs:
        row["evaluated_seconds"] = min(sf.info(row[side]).duration for side in ("reference", "generated"))
    predictor = initialize_predictor(str(args.checkpoint))
    with torch.inference_mode():
        references = score_side(predictor, pairs, "reference", args.batch_size)
        generated = score_side(predictor, pairs, "generated", args.batch_size)
    manifest = jsonl(args.manifest)
    means = {side: {key:fmean(row[key] for row in items) for key in AXES}
             for side, items in (("reference", references), ("reconstruction", generated))}
    stats = {axis:{key:value for key, value in paired_summary(manifest, references, generated, axis).items()
                   if key != "scores"} for axis in AXES}
    for pair, before, after in zip(pairs, references, generated, strict=True):
        pair["reference_scores"] = {axis:before[axis] for axis in AXES}
        pair["generated_scores"] = {axis:after[axis] for axis in AXES}
    write_json(args.out, dict(rows=len(pairs), axes=AXES, means=means, paired_reconstruction_minus_reference=stats,
                             per_item=pairs, weights_sha256=ckpt_sha, version=version("audiobox-aesthetics"),
                             alignment="start-aligned shared duration",
                             manifest_sha256=file_sha(args.manifest), generation_sha256=file_sha(args.results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "results", "checkpoint", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--expected", type=int, default=200)
    run(parser.parse_args())

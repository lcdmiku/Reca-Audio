"""Score paired generated WAV files using explicitly selected embedding backends."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from statistics import fmean

from paired_metrics import check_coverage, index
from prepare_base_data import file_sha, jsonl
from run_base_stage import CODEC_SAMPLE_RATE, MAX_RECONSTRUCTION_FRAMES, TARGET_SECONDS


def pair_inputs(manifest, results, *, require_generation_budget=False):
    expected = index(jsonl(manifest), "reference")
    actual = index(jsonl(results), "generation")
    check_coverage(expected, actual, "generation")
    if not expected:
        raise ValueError("Empty scoring manifest")
    output = []
    for key, row in expected.items():
        record = actual[key]
        if record.get("status") != "ok":
            raise ValueError(f"Generation failed for {key}")
        if require_generation_budget and (record.get("generation_target_seconds") != TARGET_SECONDS
                                          or not 1 <= record.get("reconstruction_frames", 0) <= MAX_RECONSTRUCTION_FRAMES):
            raise ValueError(f"Missing or invalid 10-second generation budget for {key}")
        for path, digest in ((row["audio"], row["audio_sha256"]), (record["wav"], record["wav_sha256"])):
            if file_sha(Path(path)) != digest:
                raise ValueError(f"Audio SHA256 mismatch for {key}: {path}")
        output.append(dict(id=key, caption=row["caption"], source_group=row.get("source_group"),
                           reference=row["audio"], generated=record["wav"]))
    return output


def scoring_frames(reference_frames, reference_rate):
    return min(TARGET_SECONDS * CODEC_SAMPLE_RATE,
               round(reference_frames * CODEC_SAMPLE_RATE / reference_rate))


def align_scoring_pair(pair, directory, index):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    reference, reference_rate = sf.read(pair["reference"], dtype="float32", always_2d=True)
    generated, generated_rate = sf.read(pair["generated"], dtype="float32", always_2d=True)
    frames = scoring_frames(len(reference), reference_rate)
    if frames <= 0 or len(generated) == 0 or generated_rate != CODEC_SAMPLE_RATE:
        raise ValueError(f"Invalid reference length or generated audio for {pair['id']}")
    if not np.isfinite(reference).all() or not np.isfinite(generated).all():
        raise ValueError(f"Nonfinite audio for {pair['id']}")

    divisor = math.gcd(reference_rate, CODEC_SAMPLE_RATE)
    reference_clip = resample_poly(reference, CODEC_SAMPLE_RATE // divisor, reference_rate // divisor, axis=0)[:frames]
    padding = max(0, frames - len(generated))
    generated_clip = np.pad(generated[:frames], ((0, padding), (0, 0))) if padding else generated[:frames]
    if not (len(reference_clip) == len(generated_clip) == frames):
        raise ValueError(f"Scoring lengths differ after alignment for {pair['id']}")
    ref_path, gen_path = (directory / f"{index:06d}_{side}.wav" for side in ("reference", "generated"))
    sf.write(ref_path, reference_clip, CODEC_SAMPLE_RATE, subtype="FLOAT")
    sf.write(gen_path, generated_clip, CODEC_SAMPLE_RATE, subtype="FLOAT")
    return dict(pair, reference=str(ref_path), generated=str(gen_path),
                reference_original_frames=len(reference), reference_original_sample_rate=reference_rate,
                generated_original_frames=len(generated), generated_padding_frames=padding,
                evaluated_sample_rate=CODEC_SAMPLE_RATE, evaluated_frames=frames,
                evaluated_reference_sha256=file_sha(ref_path), evaluated_generated_sha256=file_sha(gen_path))


def embed_clap_text_batch(model, captions):
    # LAION CLAP squeezes the tokenizer batch axis when a batch has one caption.
    batch = captions * 2 if len(captions) == 1 else captions
    return model.get_text_embedding(batch, use_tensor=False)[:len(captions)]


def score_clap(pairs, checkpoint, repo, device):
    import numpy as np
    import torch

    sys.path.insert(0, str(repo / "runs/Benchmark"))
    from common.metrics import get_clap

    os.environ["CLAP_CKPT"] = str(checkpoint)
    with torch.inference_mode():
        model = get_clap(device)
        # Non-fusion LAION CLAP randomly crops files longer than its input window.
        audio_embeddings = []
        numpy_state = np.random.get_state()
        try:
            for row in pairs:
                digest = hashlib.sha256(f"260204683:clap:{row['id']}".encode()).digest()
                seed = int.from_bytes(digest[:4], "big")
                np.random.seed(seed)
                embedding = model.get_audio_embedding_from_filelist(x=[row["generated"]], use_tensor=False)
                audio_embeddings.append(np.asarray(embedding, dtype=np.float64))
                row["clap_crop_seed"] = seed
        finally:
            np.random.set_state(numpy_state)
        audio = np.concatenate(audio_embeddings, axis=0)
        texts = [row["caption"] for row in pairs]
        text = np.concatenate([embed_clap_text_batch(model, texts[i:i + 32])
                               for i in range(0, len(texts), 32)])
    if audio.shape != text.shape or audio.shape[0] != len(pairs):
        raise ValueError("CLAP embedding count or shape mismatch")
    magnitudes = np.linalg.norm(audio, axis=1) * np.linalg.norm(text, axis=1)
    if (magnitudes <= 0).any():
        raise ValueError("CLAP produced a zero embedding")
    scores = (audio * text).sum(axis=1) / magnitudes
    if not np.isfinite(scores).all():
        raise ValueError("CLAP produced nonfinite scores")
    for row, score in zip(pairs, scores):
        row["clap_nonfusion"] = float(score)


def score_passt(pairs, stability_repo, device):
    import torch

    sys.path.insert(0, str(stability_repo / "src"))
    from passt_kld import get_basic_model, return_probabilities

    weights = Path(torch.hub.get_dir()) / "checkpoints/passt-s-f128-p16-s10-ap.476-swa.pt"
    digest = file_sha(weights)
    if digest != "302903fa8c4aee817b11dc982da0b29aaf8d11a3e722420476d0a12c9db70c2c":
        raise ValueError(f"Unexpected PaSST checkpoint SHA256: {digest}")
    torch.cuda.set_device(torch.device(device))
    model = get_basic_model(mode="logits").to(device).eval()
    with torch.inference_mode():
        for row in pairs:
            ref = return_probabilities(model, row["reference"], collect="mean")
            generated = return_probabilities(model, row["generated"], collect="mean")
            # Stability's published aggregator uses KL(generated || reference).
            value = float(torch.nn.functional.kl_div((ref + 1e-6).log(), generated, reduction="sum"))
            if not math.isfinite(value):
                raise ValueError(f"PaSST produced nonfinite KL for {row['id']}")
            row["kl_passt_stable_audio"] = value
    return digest


def score_frechet(pairs, backend, repo, device):
    import numpy as np
    import torch

    sys.path.insert(0, str(repo / "runs/Benchmark"))
    from common.metrics import frechet_distance, panns_outputs

    if backend == "cnn14":
        reference = panns_outputs([row["reference"] for row in pairs], device)[1]
        generated = panns_outputs([row["generated"] for row in pairs], device)[1]
        result = dict(fd_cnn14=frechet_distance(generated, reference),
                      checkpoint_sha256=file_sha(Path.home() / "panns_data/Cnn14_mAP=0.431.pth"))
    else:
        import soundfile as sf

        hub = Path(torch.hub.get_dir())
        source = hub / "harritaylor_torchvggish_master"
        weights = hub / "checkpoints/vggish-10086976.pth"
        source_sha = file_sha(source / "torchvggish/vggish.py")
        weights_sha = file_sha(weights)
        model = torch.hub.load(str(source), "vggish", source="local", postprocess=False).eval().to(device)

        def embeddings(key):
            features = []
            with torch.inference_mode():
                for row in pairs:
                    audio, rate = sf.read(row[key], dtype="float32", always_2d=True)
                    feature = model(audio.mean(axis=1), rate).cpu().numpy()
                    if feature.ndim != 2 or feature.shape[1] != 128 or not len(feature) or not np.isfinite(feature).all():
                        raise ValueError(f"Invalid VGGish frames for {row['id']}/{key}")
                    row[f"{key}_vggish_frames"] = len(feature)
                    features.append(feature)
            return np.concatenate(features, axis=0)

        reference = embeddings("reference")
        generated = embeddings("generated")
        result = dict(fad_torchvggish_raw=frechet_distance(generated, reference),
                      vggish_source_sha256=source_sha, checkpoint_sha256=weights_sha,
                      reference_embedding_count=len(reference), generated_embedding_count=len(generated))
    if not np.isfinite(reference).all() or not np.isfinite(generated).all():
        raise ValueError("Nonfinite Fréchet input features")
    return result


def score_backends(pairs, args):
    means = {}
    if args.clap_checkpoint:
        score_clap(pairs, args.clap_checkpoint, args.repo, args.device)
        means["clap_nonfusion"] = fmean(row["clap_nonfusion"] for row in pairs)
        means["clap_checkpoint_sha256"] = file_sha(args.clap_checkpoint)
    if args.stability_repo:
        means["passt_checkpoint_sha256"] = score_passt(pairs, args.stability_repo, args.device)
        means["kl_passt_stable_audio"] = fmean(row["kl_passt_stable_audio"] for row in pairs)
        means["passt_source_sha256"] = file_sha(args.stability_repo / "src/passt_kld.py")
    if args.frechet_backend:
        means.update(score_frechet(pairs, args.frechet_backend, args.repo, args.device))
    return means


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "results", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--clap-checkpoint", type=Path)
    parser.add_argument("--stability-repo", type=Path, help="Use the pinned Stability-AI PaSST implementation")
    parser.add_argument("--frechet-backend", choices=("cnn14", "vggish"))
    parser.add_argument("--scratch-dir", type=Path, help="Temporary storage for the aligned scoring WAV pairs")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not (args.clap_checkpoint or args.stability_repo or args.frechet_backend):
        parser.error("Select at least one scoring backend")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    original = pair_inputs(args.manifest, args.results, require_generation_budget=True)
    with tempfile.TemporaryDirectory(prefix="uniaudio-scoring-", dir=args.scratch_dir or args.out.parent) as directory:
        pairs = [align_scoring_pair(row, Path(directory), i) for i, row in enumerate(original)]
        means = score_backends(pairs, args)
    for row, sources in zip(pairs, original, strict=True):
        row.update(reference=sources["reference"], generated=sources["generated"])
    report = dict(rows=len(pairs), means=means, generation_target_seconds=TARGET_SECONDS,
                  alignment="first min(10s, reference duration), resampled to 24kHz, pad short generated tail with silence",
                  manifest_sha256=file_sha(args.manifest),
                  generation_sha256=file_sha(args.results), per_item=pairs)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

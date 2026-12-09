"""Summarize the frozen UniAudio baseline as outcomes become available."""

import argparse
import json
from pathlib import Path

from run_base_stage import write_json


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def metric(run, file, name, count, paper=None, protocol=None):
    path = run / file
    payload = read(path)
    if payload is None:
        return dict(value=None, expected=count, paper=paper, protocol=protocol, artifact=str(path))
    if payload["rows"] != count:
        raise ValueError(f"Unexpected metric coverage: {path}")
    value = payload.get("means", payload)[name]
    return dict(value=value, expected=count, covered=payload["rows"], paper=paper, protocol=protocol,
                artifact=str(path))


def summarize(root):
    selection = read(root/"selection.json")
    if selection is None:
        return dict(state="development_incomplete", root=str(root))
    name = selection["selected"]
    test = root/"test"/name
    result = {
        "AudioCaps T2A": {
            "CLAP": metric(test, "tta/clap.json", "clap_nonfusion", 883, 0.17, "LAION non-fusion, local unique-audio split"),
            "KL": metric(test, "tta/passt_kl.json", "kl_passt_stable_audio", 883, 3.26, "Stability PaSST, local unique-audio split"),
            "FD (CNN14)": metric(test, "tta/cnn14.json", "fd_cnn14", 883, 50.69, "CNN14 local fallback, paper backend not verified"),
            "FD (OpenL3)": dict(value=None, expected=883, paper=50.69, protocol="OpenL3 implementation pending"),
        },
        "MusicCaps T2M": {
            "CLAP": metric(test, "ttm/clap.json", "clap_nonfusion", 1000, protocol="LAION non-fusion, local fixed subset"),
            "KL (Stability PaSST)": metric(test, "ttm/passt_kl.json", "kl_passt_stable_audio", 1000, 1.80,
                                           "Stability PaSST fallback to MusicGen protocol"),
            "FAD (TorchVGGish)": metric(test, "ttm/vggish.json", "fad_torchvggish_raw", 1000, 3.44,
                                         "TorchVGGish raw embeddings, local fixed subset"),
        },
        "AudioCaps Caption": {
            "CIDEr": metric(test, "audio_caption/cider.json", "cider", 883, 0.69, "single reference COCO CIDEr"),
            "GPT Relevance": dict(value=None, expected=883, paper=5.51, protocol="GPT judge pending"),
            "GPT Fluency": dict(value=None, expected=883, paper=8.31, protocol="GPT judge pending"),
        },
        "MusicCaps Caption": {
            "GPT Relevance": dict(value=None, expected=1000, paper=5.14, protocol="GPT judge pending"),
            "GPT Fluency": dict(value=None, expected=1000, paper=8.00, protocol="GPT judge pending"),
        },
        "MMAU-test-mini": {
            "Accuracy": metric(test, "qa/merged/accuracy.json", "accuracy", 1000, protocol="official option matching"),
        },
        "VCTK Codec": {
            "STOI": metric(root, "test/codec/vctk/stoi.json", "stoi", 200, protocol="pystoi 10 kHz, paired shared prefix"),
        },
    }
    coverage = {str(path.parent.relative_to(root)): read(path) for path in (root/"test").glob("*/*/merged/coverage.json")}
    coverage.update({str(path.parent.relative_to(root)): read(path)
                     for path in (root/"test/codec").glob("*/merged/coverage.json")})
    generation = {}
    for task in ("tta", "ttm"):
        scores = read(test/task/"clap.json")
        if scores is not None:
            pairs = scores["per_item"]
            generation[task] = dict(pairs=len(pairs), sample_rate=24000,
                                    generated_under_ten=sum(p["generated_original_frames"] < 240000 for p in pairs),
                                    padded_for_scoring=sum(p["generated_padding_frames"] > 0 for p in pairs),
                                    evaluated_under_ten=sum(p["evaluated_frames"] < 240000 for p in pairs))
    completion = read(root/"completion.json")
    return dict(state=completion["state"] if completion else "formal_running", checkpoint=name, selection=selection,
                completion=completion, results=result, coverage=coverage, generation_duration=generation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, summarize(args.root.resolve()))

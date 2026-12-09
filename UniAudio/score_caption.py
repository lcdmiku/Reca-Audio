"""Score aligned audio captions with the COCO Caption PTB tokenizer and CIDEr."""

import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

from paired_metrics import check_coverage, index
from prepare_base_data import file_sha, jsonl


def score(manifest, results):
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    refs = index(jsonl(manifest), "reference")
    predictions = index(jsonl(results), "prediction")
    check_coverage(refs, predictions, "caption")
    if len(refs) < 2:
        raise ValueError("CIDEr requires a corpus to estimate document frequencies")
    reference_text = {}
    prediction_text = {}
    for item, ref in refs.items():
        row = predictions[item]
        if row.get("status") != "ok" or not row.get("prediction", "").strip():
            raise ValueError(f"Missing caption prediction for {item}")
        reference_text[item] = [{"caption": ref["caption"]}]
        prediction_text[item] = [{"caption": row["prediction"]}]

    tokenizer = PTBTokenizer()
    tokenized_refs = tokenizer.tokenize(reference_text)
    tokenized_predictions = tokenizer.tokenize(prediction_text)
    check_coverage(refs, tokenized_refs, "tokenized reference")
    check_coverage(refs, tokenized_predictions, "tokenized prediction")
    if any(len(values) != 1 or not values[0] for rows in (tokenized_refs, tokenized_predictions)
           for values in rows.values()):
        raise ValueError("PTB returned an empty or incomplete caption")
    mean, sample_scores = Cider().compute_score(tokenized_refs, tokenized_predictions)
    if len(sample_scores) != len(refs) or not all(math.isfinite(value) for value in sample_scores):
        raise ValueError("CIDEr produced missing or invalid values")
    if not math.isclose(mean, fmean(sample_scores), abs_tol=1e-12):
        raise ValueError("CIDEr's mean disagrees with its per-item scores")
    return dict(rows=len(refs), cider=float(mean), backend="pycocoevalcap",
                backend_version=version("pycocoevalcap"), references_per_item=1,
                manifest_sha256=file_sha(manifest), prediction_sha256=file_sha(results),
                per_item=[dict(id=item, source_group=refs[item]["source_group"], cider=float(value))
                          for item, value in zip(tokenized_refs, sample_scores)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "results", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    report = score(args.manifest, args.results)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

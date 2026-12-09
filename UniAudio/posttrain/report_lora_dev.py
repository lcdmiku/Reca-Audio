"""Build a common scored cohort and report four-arm development contrasts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from paired_metrics import check_coverage, index, paired_summary


ARMS = ("base", "reca", "t2a", "mix")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, value, jsonl=False):
    with path.open("x", encoding="utf-8") as file:
        if jsonl:
            for row in value:
                file.write(json.dumps(row, ensure_ascii=False)+"\n")
        else:
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")


def mean_if_present(records, field):
    values = [row[field] for row in records if field in row]
    return mean(values) if values else None


def prepare(args, manifest):
    expected = index(manifest, "dev source")
    joined, coverage = {}, {}
    cohort = set(expected)
    for arm in args.arms:
        ar = index(rows(args.eval/arm/"ar.jsonl"), f"{arm} AR")
        decoded = index(rows(args.eval/arm/"decode.jsonl"), f"{arm} decode")
        check_coverage(expected, ar, arm+" AR")
        check_coverage(expected, decoded, arm+" decode")
        ready = {key for key in expected if ar[key]["status"] == "ok" and decoded[key]["status"] == "ok"}
        cohort &= ready
        joined[arm] = decoded
        coverage[arm] = dict(rows=len(ar), ar_ok=sum(r["status"] == "ok" for r in ar.values()),
                             audio_ok=len(ready), failure_ids=sorted(set(expected)-ready),
                             reason_eos=sum(r["reasoning_eos"] for r in ar.values()),
                             reconstruction_eos=sum(r["reconstruction_eos"] for r in ar.values()),
                             reason_invalid_samples=sum(r.get("reason_invalid",0)>0 for r in ar.values()),
                             reconstruction_invalid_samples=sum(r.get("reconstruction_invalid",0)>0 for r in ar.values()),
                             mean_reason_frames=mean_if_present(ar.values(), "reason_frames"),
                             mean_reconstruction_frames=mean_if_present(ar.values(), "reconstruction_frames"))
    subset = [row for row in manifest if row["id"] in cohort]
    write(args.eval/"coverage.json", coverage)
    write(args.eval/"common_manifest.jsonl", subset, jsonl=True)
    for arm, result in joined.items():
        write(args.eval/arm/"common_decoded.jsonl", [result[row["id"]] for row in subset], jsonl=True)


def report(args, manifest):
    expected = index(manifest, "dev source")
    common = rows(args.eval/"common_manifest.jsonl")
    arms = json.loads((args.eval/"coverage.json").read_text())
    scores = {}
    for arm in args.arms:
        scores[arm] = json.loads((args.eval/arm/"metrics.json").read_text())
        teacher = index(rows(args.eval/arm/"teacher.jsonl"), f"{arm} teacher")
        check_coverage(expected, teacher, f"{arm} teacher")
        metric = arms[arm]
        metric["generated"] = scores[arm]["means"]
        metric["teacher_forced"] = {}
        for task in ("t2a","reca"):
            totals = Counter()
            for row in teacher.values():
                totals.update(row[task])
            metric["teacher_forced"][task] = {
                stage: dict(tokens=count, nll=totals[f"{stage}_nll_sum"]/count, accuracy=totals[f"{stage}_correct"]/count)
                for stage in ("reason","reconstruction") if (count := totals[f"{stage}_count"])
            }
    contrasts = [(arm, "base") for arm in args.arms if arm != "base"]
    contrasts.extend((after, before) for after, before in (
        ("mix", "t2a"), ("restore_both", "restore_reconstruction"), ("t2a_restore_aux", "t2a")
    ) if after in args.arms and before in args.arms)
    pairs = {f"{candidate}_minus_{base}": paired_summary(
        common, scores[base]["per_item"], scores[candidate]["per_item"], "clap_nonfusion"
    ) for candidate, base in contrasts}
    write(args.eval/"development_results.json",
          dict(expected=len(manifest), jointly_scored=len(common), arms=arms, paired_clap=pairs))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("mode",choices=("prepare","report"))
    options=parser.parse_args()
    manifest=rows(options.manifest)
    if len(manifest)!=100:
        raise ValueError("Expected the frozen 100-item AudioCaps development cohort")
    (prepare if options.mode=="prepare" else report)(options, manifest)

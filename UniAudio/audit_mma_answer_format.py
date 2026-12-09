"""Check how output formatting affects the saved MMAU results."""

import argparse
import re
import runpy
from collections import defaultdict
from pathlib import Path

from paired_metrics import check_coverage, index
from prepare_base_data import file_sha, jsonl
from run_base_stage import write_json


OPTION = re.compile(r"^\(([A-Z])\)\s*(\S.*)$", flags=re.IGNORECASE)
LABEL_ONLY = re.compile(r"(?:\(([A-Z])\)|([A-Z])[.)]?)", flags=re.IGNORECASE)


def exact_response(prediction, choices):
    response = re.sub(r"^\s*Answer\s*:\s*", "", prediction.strip(), flags=re.IGNORECASE)
    if label := LABEL_ONLY.fullmatch(response):
        value = (label[1] or label[2]).upper()
        return (value, "label_only") if value in choices else (None, "other")
    text = " ".join(response.rstrip(".!?").casefold().split())
    matches = [label for label, option in choices.items()
               if text == " ".join(option.rstrip(".!?").casefold().split())]
    return (matches[0], "option_text_only") if len(matches) == 1 else (None, "other")


def audit(manifest, results, matching):
    truth = index(jsonl(manifest), "MMAU")
    predictions = index(jsonl(results), "prediction")
    check_coverage(truth, predictions, "MMAU")
    rows = []
    for key, item in truth.items():
        output = predictions[key]
        if output["status"] != "ok":
            raise ValueError(f"Invalid original result at {key}")
        choices = {}
        for option in item["choices"]:
            match = OPTION.fullmatch(option.strip())
            if match is None or match[1].upper() in choices:
                raise ValueError(f"Invalid labeled option at {key}: {option}")
            choices[match[1].upper()] = match[2]
        gold = OPTION.fullmatch(item["answer"].strip())
        if gold is None or gold[1].upper() not in choices:
            raise ValueError(f"Answer not in labeled options at {key}")
        raw = output["prediction"]
        official = bool(matching(item["answer"], raw, item["choices"]))
        if official != bool(output["accuracy"]):
            raise ValueError(f"Recorded score differs from official-style scoring at {key}")
        label, style = exact_response(raw, choices)
        exact = label == gold[1].upper()
        rows.append(dict(id=key, domain=item["task"], gold_label=gold[1].upper(), exact_label=label,
                         option_count=len(choices), label_after_d=any(label > "D" for label in choices),
                         response_format=style, official_correct=official, exact_format_correct=exact,
                         recovered_by_format=exact and not official, permissive_correct=official or exact))
    cohorts = defaultdict(list)
    for item in rows:
        cohorts[item["domain"]].append(item)
    cohorts["all"] = rows
    summary = {}
    for name, items in cohorts.items():
        summary[name] = dict(rows=len(items), official_correct=sum(row["official_correct"] for row in items),
                             permissive_correct=sum(row["permissive_correct"] for row in items),
                             recovered_by_format=sum(row["recovered_by_format"] for row in items),
                             questions_with_label_after_d=sum(row["label_after_d"] for row in items),
                             label_only=sum(row["response_format"] == "label_only" for row in items),
                             option_text_only=sum(row["response_format"] == "option_text_only" for row in items))
    return dict(cohorts=summary, manifest_sha256=file_sha(manifest), results_sha256=file_sha(results), per_item=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "results", "repo", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    official = runpy.run_path(str(args.repo / "runs/Benchmark/MMAU/evaluate.py"))["string_match"]
    write_json(args.out, audit(args.manifest, args.results, official))

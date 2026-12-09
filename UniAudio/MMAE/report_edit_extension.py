"""Compare independent MMAE edits with identical evaluation inputs for both arms."""

from collections import Counter
import json
from pathlib import Path
import sys

from paired_metrics import check_coverage, index, paired_summary
from run_base_stage import file_sha, jsonl


def report(run, prior):
    arms = ("t2a", "t2a_restore_aux")
    fields = dict(IFR="instruction_following", CR="consistency", EMR="exact_match", Coverage="generated")
    rows = jsonl(run/"data/editor.jsonl")
    ids = index(rows, "extension")
    metadata = index(json.loads((run/"data/judge_meta.json").read_text()), "judge")
    check_coverage(ids, metadata, "judge metadata")
    old = index(jsonl(prior/"data/editor.jsonl"), "original")
    assert not (ids.keys() & old.keys() or {r["audio_sha256"] for r in rows} &
                {r["audio_sha256"] for r in old.values()})
    assert len(rows) == len({r["audio_sha256"] for r in rows})

    new, reference = [json.loads((root/"judge/summary.json").read_text()) for root in (run, prior)]
    for field in ("batch", "concurrency", "temperature", "top_k_disabled", "top_p", "max_new_tokens",
                  "judge_seed", "max_rubric_attempts"):
        assert new["config"][field] == reference["config"][field], field
    for field in ("checkpoint_hashfile", "dtype", "checkpoint_revision", "backend", "tokenizer_padding_side"):
        assert new["judge"][field] == reference["judge"][field], field
    assert new["config"]["metadata_sha256"] == file_sha(run/"data/judge_meta.json")

    samples, media, official = {}, {}, {}
    for arm in arms:
        media[arm] = index(json.loads((run/f"predictions/{arm}_media.json").read_text()), arm)
        paths = run/"judge"/arm
        samples[arm] = index([dict(r,id=r["sample_id"],generated=int(r["has_prediction"]))
                              for r in json.loads((paths/"per_sample.json").read_text())], arm)
        check_coverage(ids, samples[arm], arm)
        check_coverage(ids, media[arm], arm)
        votes = jsonl(paths/"results.jsonl")
        counts = Counter((r["sample_id"], len(r["scores"])) for r in votes)
        assert {r["sample_id"] for r in votes} == set(ids)
        assert len(votes) == len({(r["sample_id"],r["rubric_id"]) for r in votes})
        for key, row in samples[arm].items():
            assert bool(row["generated"]) == (media[arm][key]["status"] == "ok")
            expected = 3 if row["generated"] else 0
            if any(sample == key and number != expected for sample, number in counts):
                raise ValueError(f"Rubric vote coverage failed for {arm}/{key}")
        official[arm] = new["arms"][arm]

    for key in ids:
        a,b = [media[arm][key]["editor"] for arm in arms]
        assert a["seed"] == b["seed"]
        if "prefix_sha256" in a and "prefix_sha256" in b:
            assert a["prefix_sha256"] == b["prefix_sha256"]

    strata = {"all":rows, "addition":[], "removal":[], "other":[]}
    for row in rows:
        group = "+".join(sorted(op["operation"] for op in metadata[row["id"]]["operations"]))
        strata[group if group in ("addition","removal") else "other"].append(row)
    result = {}
    for group, subset in strata.items():
        shared = [r for r in subset if all(samples[arm][r["id"]]["generated"] for arm in arms)]
        result[group] = {}
        for label, cohort in (("official",subset), ("jointly_generated",shared)):
            pair = [[samples[arm][r["id"]] for r in cohort] for arm in arms]
            result[group][label] = {
                name: paired_summary(cohort,*pair,field) for name,field in fields.items()
                if cohort and (label == "official" or name != "Coverage")
            }
    failures = {arm:[row for row in entries.values() if row["status"]!="ok"] for arm,entries in media.items()}
    with (run/"edit_extension_results.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(official=official, by_stratum=result, failures=failures,
                       transport_errors=new["transport_errors"]),stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    run, prior = map(Path, sys.argv[1:])
    report(run, prior)

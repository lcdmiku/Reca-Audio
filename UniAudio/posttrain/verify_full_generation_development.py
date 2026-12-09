"""Audit paired generation coverage and the earliest failed audio stage."""

import argparse
from collections import Counter
import json
from pathlib import Path

from paired_metrics import check_coverage, index
from run_base_stage import file_sha, jsonl


ARMS = ("base", "reca", "t2a", "mix")


def verify_audio(row):
    path = Path(row["wav"])
    if file_sha(path) != row["wav_sha256"]:
        raise ValueError(f"Unverified WAV for {row['id']}")


def phase(row):
    if row["status"] == "ok":
        return "generated"
    if row["reconstruction_eos"] and not row["reasoning_eos"]:
        return "reconstruction_eos_before_reasoning_eos"
    if not row["reasoning_eos"]:
        return "missing_reasoning_eos"
    if not row["reconstruction_bos"]:
        return "missing_reconstruction_bos"
    return "invalid_reconstruction"


def audit(run, reference, base_edit, arms=ARMS):
    tta = index(jsonl(reference), "frozen AudioCaps")
    edit = index(jsonl(run / "data/editor.jsonl"), "frozen MMAE")
    frozen = index(jsonl(run / "tta/base/ar.jsonl"), "frozen Base T2A")
    edit_base = index(json.loads(base_edit.read_text(encoding="utf-8")), "frozen Base Edit")
    check_coverage(edit, edit_base, "Base Edit")
    summary = {"tta": {}, "edit": {"base": {
        "expected": len(edit),
        "decoded": sum(row["status"] == "ok" for row in edit_base.values()),
    }}}
    for arm in arms:
        ar = index(jsonl(run / f"tta/{arm}/ar.jsonl"), f"{arm} T2A")
        decoded = index(jsonl(run / f"tta/{arm}/decode.jsonl"), f"{arm} T2A decode")
        check_coverage(tta, ar, f"{arm} T2A")
        check_coverage(tta, decoded, f"{arm} T2A decode")
        for sample, row in ar.items():
            if any(row[field] != frozen[sample][field] for field in ("seed", "prefix_sha256")):
                raise ValueError(f"Unpaired T2A prompt or seed for {arm}/{sample}")
        for row in decoded.values():
            if row["status"] == "ok":
                verify_audio(row)
        summary["tta"][arm] = dict(expected=len(tta), stages=Counter(map(phase, ar.values())),
                                   decoded=sum(row["status"] == "ok" for row in decoded.values()))
        if arm == "base":
            continue
        media = index(json.loads((run / f"predictions/{arm}_media.json").read_text(encoding="utf-8")), arm)
        check_coverage(edit, media, f"{arm} Edit")
        for sample, row in media.items():
            old = edit_base[sample]["editor"]
            new = row["editor"]
            if new["seed"] != old["seed"] or (
                "prefix_sha256" in new and new["prefix_sha256"] != old["prefix_sha256"]
            ):
                raise ValueError(f"Unpaired Edit prompt or seed for {arm}/{sample}")
        summary["edit"][arm] = dict(expected=len(edit),
                                    stages=Counter(phase(row["editor"]) for row in media.values()),
                                    decoded=sum(row["status"] == "ok" for row in media.values()))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "reference", "base-edit", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    args = parser.parse_args()
    result = audit(args.run, args.reference, args.base_edit, args.arms)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")

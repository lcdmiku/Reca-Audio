"""Validate complete stage output and summarize UniAudio smoke diagnostics."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from paired_metrics import check_coverage, index
from prepare_base_data import file_sha, jsonl


STAGES = (
    "caps_audio_encode", "caps_music_encode", "qa_encode", "vctk_encode", "val_encode", "music_encode",
    "tta_tokens", "ttm_tokens", "caps_audio", "caps_music", "qa", "tta_audio", "ttm_audio",
    "vctk_reconstruction", "val_reconstruction", "music_reconstruction",
)


def summarize(root, qa_dir=None):
    stages, problems = {}, []
    for name in STAGES:
        path = qa_dir if name == "qa" and qa_dir else root / name
        try:
            protocol = json.loads((path / "protocol.json").read_text())
            manifest = Path(protocol["manifest"])
            if file_sha(manifest) != protocol["manifest_sha256"]:
                raise ValueError("Manifest was changed after inference")
            expected = index(jsonl(manifest), name)
            actual = index(jsonl(path / "results.jsonl"), name)
            check_coverage(expected, actual, name)
            outcomes = Counter(row["status"] for row in actual.values())
            summary = json.loads((path / "summary.json").read_text())
            if len(expected) != 20 or summary["rows"] != len(expected) or outcomes != {"ok": len(expected)} or summary["failed"]:
                raise ValueError(f"Incomplete stage: expected={len(expected)}, outcomes={outcomes}")
            summary["median_sample_seconds"] = median(row["seconds"] for row in actual.values())
            if name == "qa":
                correct = sum(row["accuracy"] for row in actual.values())
                summary.update(correct=correct, accuracy=correct / len(expected))
            if protocol["stage"] == "decode":
                for row in actual.values():
                    if row["sample_rate"] != 24000 or file_sha(Path(row["wav"])) != row["wav_sha256"]:
                        raise ValueError(f"Output WAV changed: {row['id']}")
                summary["median_output_seconds"] = median(row["frames"] / row["sample_rate"] for row in actual.values())
            stages[name] = dict(summary, output_dir=str(path.resolve()))
        except (OSError, ValueError, KeyError) as exc:
            problems.append(dict(stage=name, error=str(exc)))
    return dict(passed=not problems, stages=stages, problems=problems)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--qa-dir", type=Path, help="Use a separate MMAU retry directory")
    args = parser.parse_args()
    result = summarize(args.root, args.qa_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(not result["passed"]))

"""Verify source-stream ablation assets, smoke results and final training parity."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys


STREAMS = ("reason", "reconstruction")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_cache(prior, restore, manifest, target, source):
    protocol = read(prior / "t2a_restore_aux/result.json")["protocol"]
    source_manifest = restore / "source_manifest.jsonl"
    target_rows, source_rows, receipts = map(rows, (manifest, source_manifest, restore / "source_tokens_receipt.jsonl"))
    assert len(target_rows) == len(source_rows) == len(receipts) == 2048
    assert sha(manifest) == protocol["manifest_sha256"]
    assert sha(source_manifest) == protocol["source_manifest_sha256"]
    source_digest, target_digest = hashlib.sha256(), hashlib.sha256()
    for y, x, receipt in zip(target_rows, source_rows, receipts, strict=True):
        assert y["id"] == x["id"] == receipt["id"] and y["position"] == x["position"]
        assert y["audio_sha256"] == x["target_audio_sha256"] and x["audio_sha256"] == receipt["audio_sha256"]
        for kind in ("reason", "semantic"):
            name = f"{y['id']}_{kind}.pt"
            actual = sha(source / name)
            assert actual == receipt[kind], name
            source_digest.update(actual.encode("ascii"))
            target_digest.update(sha(target / name).encode("ascii"))
    assert source_digest.hexdigest() == protocol["source_tokens_sha256"]
    assert target_digest.hexdigest() == protocol["token_files_sha256"]
    print("Verified 2,048 paired clips and 8,192 cached source/target tensor files")


def log_records(path, prefix):
    return [json.loads(line[len(prefix):]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith(prefix)]


def verify_run(prior, run, mode):
    smoke = mode == "smoke"
    n = 2 if smoke else 256
    b = read(prior / "t2a_restore_aux/result.json")
    baseline = log_records(prior / "t2a_restore_aux/train.log", "Train ")
    probes = {1, 2} if smoke else {1, 64, 128, 192, 256}
    checked = {}
    for stream in STREAMS:
        folder = run / stream
        log = folder / "train.log"
        result = read(folder / ("result_step_0002.json" if smoke else "result.json"))
        protocol = result["protocol"]
        assert result["successful_updates"] == n
        assert result["resumed_after"] == int(smoke)
        assert protocol["source_stream"] == stream
        for key, value in b["protocol"].items():
            assert protocol[key] == value, key
        assert [{k: v for k, v in rank.items() if k in ("frozen_sha256", "prompt_indices")}
                for rank in result["ranks"]] == [
                   {k: v for k, v in rank.items() if k in ("frozen_sha256", "prompt_indices")} for rank in b["ranks"]
                ]
        records = log_records(log, "Train ")
        assert [(r["update"], r["exposure"]) for r in records] == [(i, i * 8) for i in range(1, n + 1)]
        assert {r["update"] for r in records if "task_gradient" in r} == probes
        for r, b_step in zip(records, baseline[:n], strict=True):
            native, auxiliary = [r["tasks"][name] for name in ("t2a", "restore_both")]
            for key in ("reason_tokens", "reconstruction_tokens"):
                assert native[key] == auxiliary[key] == b_step["tasks"]["t2a"][key]
            assert all(math.isfinite(t[k]) for t in (native, auxiliary) for k in ("reason_nll", "reconstruction_nll"))
            assert r["scale"] >= 128 and r["gradient_norm_after_clip"] <= 1.0
            if r["update"] in probes:
                assert r["masked_source_frames"] > 0
                metric = r["task_gradient"]["overall"]
                assert metric["tta_norm"] > 0 and metric["weighted_restore_norm"] > 0
                assert len(r["module_drift"]) == len(r["task_gradient"]["by_module"]) == 4
                assert all(value["samples"] == 8 for t in (native, auxiliary) for value in t["boundary"].values())
            if r["update"] == 1:
                for key in ("reason_nll", "reconstruction_nll"):
                    assert math.isclose(native[key], b_step["tasks"]["t2a"][key], rel_tol=0, abs_tol=1e-5)
        isolation = None
        if smoke:
            isolation, = log_records(log, "Source isolation ")
            assert isolation["occluded_max_abs_logit_change"] <= 1e-5
            assert isolation["visible_positive_control_max_abs_change"] > 1e-5
        checkpoint = Path(result["checkpoint"])
        commit = read(checkpoint / "COMMITTED.json")
        assert commit["update"] == n and commit["protocol"] == protocol
        assert all(sha(checkpoint / f"rank{rank:02d}.pt") == expected for rank, expected in enumerate(commit["digests"]))
        checked[stream] = dict(checkpoint=str(checkpoint), protocol=protocol, isolation=isolation,
                               probes=[r for r in records if r["update"] in probes],
                               clip_count=sum(r["clipped"] for r in records),
                               median_gradient_norm=median(r["gradient_norm_before_clip"] for r in records),
                               scale_counts=dict(Counter(r["scale"] for r in records)), resume=result["resumed_after"])
    with (run / "verified.json").open("x", encoding="utf-8") as out:
        json.dump(dict(mode=mode, updates=n, arms=checked), out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"Verified {mode} for both streams at {n} updates")


if __name__ == "__main__":
    command, *params = sys.argv[1:]
    if command == "cache":
        verify_cache(*map(Path, params))
    else:
        prior, run = map(Path, params)
        verify_run(prior, run, command)

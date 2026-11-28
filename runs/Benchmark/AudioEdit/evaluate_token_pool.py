"""Audio Edit inference with uniform compression of independent audio tokens."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from evaluate_split_edit import BASE_SHA, MEL_KEYS, ROOT as SPLIT
from evaluate_split_edit import deployment, digest, load_model, read_json, read_manifest, split_edit_session
from evaluate_split_edit import tensor_digest, write
from token_pool import pool_diagnostics, uniform_time_pool


ROOT = Path("runs/Benchmark/output/AudioEdit_token_pool_v1")
SPLIT_SCORE_SHA = "aa43fc7e914cd99caf1760c808a6ce6735fefcdadb67b77f29cd73c18f5bb542"
ARMS = {"b0": (250, .5), "b1": (125, .5), "b2": (50, .5), "b3": (50, 1.), "b4": (25, 1.)}
ACTIVE = tuple(ARMS)[1:]
ALIAS = {"a0": "a0", "a1": "a1", "b0": "l05"}
SHARED = (*MEL_KEYS, "text_projection_sha", "audio_projection_sha", "qwen_audio_sha")
SHARDS = 3


def archive():
    if not (SPLIT / "COMPLETE").is_file() or digest(SPLIT / "results.json") != SPLIT_SCORE_SHA:
        raise ValueError("Locked split evaluation is incomplete or has changed")
    return read_json(SPLIT / "results.json")


def start_protocol(out):
    archive()
    rows = read_manifest(SPLIT)
    prior = read_json(SPLIT / "inference_protocol.json")
    checkpoint = prior["checkpoint"]
    if checkpoint["sha256"] != BASE_SHA or digest(checkpoint["path"]) != BASE_SHA:
        raise ValueError("Unexpected Base weights")
    if (prior["cfg"], prior["steps"], prior["sampler"], prior["weights"]["l05"]) != (7, 100, "RF Euler", .5):
        raise ValueError("Unexpected archived inference configuration")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "inference_protocol.json"
    protocol = dict(prior, deployment=deployment(), token_pool={arm: list(spec) for arm, spec in ARMS.items()},
                    archive_token_pool_source=str(SPLIT), archive_token_pool_scores_sha256=SPLIT_SCORE_SHA,
                    pool_method="contiguous uniform temporal means in FP32, cast back before scaling",
                    shards=SHARDS, baselines=ALIAS)
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Cannot mix compression protocols in the same output directory")
    (out / "manifest.jsonl").write_bytes((SPLIT / "manifest.jsonl").read_bytes())
    write(path, protocol)
    return rows, protocol


def generate_case(session, row, root, arm, archived):
    count, weight = ARMS[arm]
    folder = root / "audio" / arm
    folder.mkdir(parents=True, exist_ok=True)
    wav = folder / f"{row['id']}.wav"
    meta = wav.with_suffix(".json")
    stats = {}

    def compress(audio):
        if len(audio) != ARMS["b0"][0]:
            raise ValueError("Unexpected number of raw audio payload positions")
        compressed = uniform_time_pool(audio, count)
        stats.update(pool_diagnostics(audio, compressed), pooled_audio_sha=tensor_digest(compressed))
        return compressed

    if meta.exists():
        record = read_json(meta)
        if (record["id"], record["seed"], record["pool"]["after"]["tokens"], record["weight"],
                record["wav_sha256"]) != (row["id"], row["seed"], count, weight, digest(wav)):
            raise ValueError(f"Stored audio does not match the compression protocol: {wav}")
        if any(record[key] != archived[key] for key in SHARED):
            raise ValueError(f"Stored condition differs from the archive: {wav}")
        return record
    waveform, trace = session(weight, transform_audio=compress)
    if any(trace[key] != archived[key] for key in SHARED):
        raise ValueError(f"Native text, audio, or Mel differs from archived λ=0.5: {row['id']}")
    n_text = trace["thinker"][0]["valid_tokens"]
    if (trace["valid_fused_tokens"] != n_text + count or trace["scaled_audio"]["shape"][0] != count
            or stats["after"]["tokens"] != count):
        raise ValueError(f"Unexpected active condition mask: {arm}/{row['id']}")
    if waveform.ndim != 2 or waveform.shape[-1] != 483328 or not torch.isfinite(waveform).all() or waveform.abs().max() <= 1e-8:
        raise ValueError(f"Invalid generated waveform: {arm}/{row['id']}")
    stats["scaled"] = dict(tokens=count, rms=trace["scaled_audio"]["rms"],
                           l2=trace["scaled_audio"]["rms"] * math.sqrt(math.prod(trace["scaled_audio"]["shape"])))
    tmp = wav.with_suffix(".tmp.wav")
    sf.write(tmp, waveform.T.numpy(), 44100, subtype="FLOAT")
    tmp.replace(wav)
    record = dict(id=row["id"], seed=row["seed"], frames=waveform.shape[-1], wav_sha256=digest(wav),
                  pool=stats, **trace)
    write(meta, record)
    print(arm, row["id"], f"audio_tokens={count} fused_tokens={trace['valid_fused_tokens']}", flush=True)
    return record


def run_row(api, row, root, arms, *, capture_hidden=False):
    if digest(row["source"]) != row["source_sha256"]:
        raise ValueError(f"Source changed: {row['id']}")
    archived = read_json(SPLIT / "audio/l05" / f"{row['id']}.json")
    session = split_edit_session(api, row, capture_hidden=capture_hidden)
    return {arm: generate_case(session, row, root, arm, archived) for arm in arms}


def link_archives(out):
    (out / "audio").mkdir(exist_ok=True)
    for name, original in ALIAS.items():
        link = out / "audio" / name
        target = (SPLIT / "audio" / original).resolve(strict=True)
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        if link.resolve(strict=True) != target:
            raise ValueError(f"Unexpected archived audio for {name}")


@torch.inference_mode()
def smoke(out):
    rows, protocol = start_protocol(out)
    api = load_model(protocol)
    trace = {}
    for kind in ("add", "remove"):
        row = next(item for item in rows if item["kind"] == kind)
        arms = tuple(ARMS) if kind == "add" else ("b0", "b4")
        records = run_row(api, row, out / "pilot", arms, capture_hidden=True)
        historic = SPLIT / "audio/l05" / f"{row['id']}.wav"
        x, sr = sf.read(historic, dtype="float32")
        y, new_rate = sf.read(out / "pilot/audio/b0" / historic.name, dtype="float32")
        archived = read_json(historic.with_suffix(".json"))
        if (sr != new_rate or not np.array_equal(x, y)
                or records["b0"]["fused_context_sha"] != archived["fused_context_sha"]):
            raise ValueError(f"B0 does not replay the archived 250-token condition: {row['id']}")
        if len({r["fused_context_sha"] for r in records.values()}) != len(records):
            raise ValueError("Smoke did not exercise distinct compression conditions")
        if kind == "add" and records["b2"]["pool"]["pooled_audio_sha"] != records["b3"]["pool"]["pooled_audio_sha"]:
            raise ValueError("B2/B3 do not share their 50-token pool")
        trace[kind] = dict(id=row["id"], b0_matches_archive_pcm=True, arms=records)
    link_archives(out)
    write(out / "condition_checks.json", dict(rows=trace, reusable_b0=True, deployment=deployment()))
    print("Smoke passed: B0 PCM parity, all masks and shared conditioning verified.", flush=True)


@torch.inference_mode()
def generate(out, shard):
    conditions = read_json(out / "condition_checks.json")
    if not conditions["reusable_b0"] or conditions["deployment"] != deployment():
        raise ValueError("Run smoke on this deployment before generation")
    rows = read_manifest(out)[shard::SHARDS]
    api = load_model(read_json(out / "inference_protocol.json"))
    for row in rows:
        run_row(api, row, out, ACTIVE)
    write(out / f"GENERATION_{shard}", dict(ids=[r["id"] for r in rows], arms=list(ACTIVE),
                                           deployment=deployment(), cuda=os.environ["CUDA_VISIBLE_DEVICES"]))


def score(out):
    from report_split_edit import METRICS, copy_diagnostic
    from score_transfer import bootstrap, score_run

    rows = read_manifest(out)
    previous = archive()
    for shard in range(SHARDS):
        marker = read_json(out / f"GENERATION_{shard}")
        if (marker["ids"], marker["arms"], marker["deployment"]) != (
                [r["id"] for r in rows[shard::SHARDS]], list(ACTIVE), deployment()):
            raise ValueError(f"Incomplete generation shard: {shard}")
    write(out / "GENERATION_COMPLETE", dict(rows=len(rows), arms=list(ACTIVE), aliases=ALIAS))
    result = score_run(out, "cuda:0", arms=ACTIVE, contrasts=())
    if result["thresholds"] != previous["thresholds"]:
        raise ValueError("Scoring thresholds differ from archived baselines")
    for key in ("metrics", "quality", "detail"):
        for name, original in ALIAS.items():
            result[key][name] = previous[key][original]
    contrasts = tuple((arm, ref) for arm in ARMS for ref in ALIAS if arm != ref) + (
        ("b2", "b1"), ("b3", "b2"), ("b4", "b3"),
    )
    result["paired"] = bootstrap(result["detail"], contrasts)
    result["source_copy_check"] = copy_diagnostic(
        out, rows, result, previous, contrasts, active=ACTIVE, aliases=ALIAS)
    result["baseline_results_sha"] = SPLIT_SCORE_SHA
    result["scoring_deployment"] = deployment()
    statistics = {}
    for arm, (count, weight) in ARMS.items():
        statistics[arm] = []
        for row in rows:
            path = out / "audio" / arm / f"{row['id']}.json"
            if arm == "b0":
                other = read_json(out / "audio/b1" / path.name)["pool"]
                before = other["before"]
                scaled = {**before, "rms": before["rms"] * weight, "l2": before["l2"] * weight}
                pool = dict(before=before, after=before, scaled=scaled, expanded_energy_retention=1.,
                            relative_reconstruction_l2=0., mean_token_cosine=1.)
            else:
                pool = read_json(path)["pool"]
            statistics[arm].append(dict(id=row["id"], weight=weight, audio_tokens=count, **pool))
    write(out / "token_statistics.json", statistics)
    write(out / "results.json", result)
    lines = ["# Audio Edit 音频 token 压缩消融", "",
             "| 条件 | " + " | ".join(label for _, _, label in METRICS) + " |",
             "|---|" + "---:|" * len(METRICS)]
    for arm in (*ARMS, "a0", "a1"):
        groups = result["metrics"][arm]["groups"]
        values = [groups[kind][key]["mean"] for kind, key, _ in METRICS]
        cells = [f"{v:.1%}" if key.endswith("_success") else f"{v:.4f}"
                 for v, (_, key, _) in zip(values, METRICS, strict=True)]
        lines.append(f"| {arm.upper()} | " + " | ".join(cells) + " |")
    lines += ["", "区间按同一源组配对重采样 10,000 次。B0 引用上一轮 λ=0.5。",
              "", "[逐样本分数与配对区间](results.json) · [逐条压缩统计](token_statistics.json)"]
    (out / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "generate", "score"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.phase == "smoke":
        smoke(args.out)
    elif args.phase == "generate":
        if args.shard is None:
            parser.error("generate requires --shard")
        generate(args.out, args.shard)
    else:
        score(args.out)

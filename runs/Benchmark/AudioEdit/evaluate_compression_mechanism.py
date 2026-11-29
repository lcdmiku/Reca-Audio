"""Compare center sampling and RMS-calibrated pooling on locked Audio Edit inputs."""

import argparse
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn.functional import normalize

from evaluate_split_edit import BASE_SHA, deployment, digest, load_model, read_json, read_manifest
from evaluate_split_edit import split_edit_session, tensor_digest, write
from evaluate_token_pool import ROOT as ARCHIVE, SHARED, SHARDS
from token_pool import center_time_samples, median_rms_alignment, pool_diagnostics, token_rms, uniform_time_pool


ROOT = Path("runs/Benchmark/output/AudioEdit_compression_mechanism_v1")
ARCHIVE_SCORE_SHA = "3d3d908cf663b90500940594035930ad5d08c1b4bf5a7e8358138bc70563336f"
ARMS = ("c0", "c1", "c2", "c3")
ACTIVE = ARMS[2:]
ALIASES = {"c0": "b0", "c1": "b2"}
WEIGHT = .5
CONTRASTS = (("c2", "c1"), ("c3", "c1"), ("c2", "c0"), ("c1", "c0"), ("c3", "c0"), ("c3", "c2"))


def read_archive():
    if not (ARCHIVE / "COMPLETE").is_file() or digest(ARCHIVE / "results.json") != ARCHIVE_SCORE_SHA:
        raise ValueError("Prior pool benchmark is incomplete or its scores changed")
    return read_json(ARCHIVE / "results.json")


def init_protocol(out):
    read_archive()
    rows = read_manifest(ARCHIVE)
    prior = read_json(ARCHIVE / "inference_protocol.json")
    base = prior["checkpoint"]
    if base["sha256"] != BASE_SHA or digest(base["path"]) != BASE_SHA:
        raise ValueError("Unexpected Base checkpoint")
    if (prior["cfg"], prior["steps"], prior["sampler"], prior["token_pool"]["b0"], prior["token_pool"]["b2"]) != (
            7, 100, "RF Euler", [250, WEIGHT], [50, WEIGHT]):
        raise ValueError("Archived C0/C1 settings differ")
    protocol = dict(prior, deployment=deployment(), mechanism_arms=dict(
        c0="identity, 250", c1="contiguous average, 50", c2="fixed center token, 50", c3="average then one global scale, 50"),
        mechanism_aliases=ALIASES, mechanism_archive=str(ARCHIVE), mechanism_archive_score_sha=ARCHIVE_SCORE_SHA,
        mechanism_audio_weight=WEIGHT, center_indices=list(range(2, 250, 5)), calibration="120 locked inputs; features only")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inference_protocol.json").exists() and read_json(out / "inference_protocol.json") != protocol:
        raise ValueError("Output already belongs to another inference protocol")
    (out / "manifest.jsonl").write_bytes((ARCHIVE / "manifest.jsonl").read_bytes())
    write(out / "inference_protocol.json", protocol)
    return rows, protocol


def old_case(row):
    if digest(row["source"]) != row["source_sha256"]:
        raise ValueError(f"Source changed: {row['id']}")
    return {arm: read_json(ARCHIVE / "audio" / original / f"{row['id']}.json")
            for arm, original in ALIASES.items()}


def measure(session, arm, archived, *, scale=1., condition_only=False):
    stats = {}

    def transform(audio):
        if len(audio) != 250:
            raise ValueError("Expected 250 valid audio tokens")
        if arm == "c0":
            unscaled = audio
        elif arm == "c2":
            unscaled = center_time_samples(audio, 50)
            if not torch.equal(unscaled, audio[2:250:5]):
                raise ValueError("C2 changed a retained audio token")
        else:
            unscaled = uniform_time_pool(audio, 50)
        if arm in ("c1", "c3") and tensor_digest(unscaled) != archived["c1"]["pool"]["pooled_audio_sha"]:
            raise ValueError("Pool means differ from archived C1")
        active = unscaled * scale if arm == "c3" else unscaled
        if arm == "c3":
            direction_error = float((normalize(active.float()) - normalize(unscaled.float())).abs().max())
            if direction_error > 2e-4:
                raise ValueError(f"C3 did not preserve token directions: {direction_error}")
            stats["direction_max_abs_error"] = direction_error
            stats["before_calibration"] = pool_diagnostics(audio, unscaled)
        stats.update(pool_diagnostics(audio, active),
                     token_rms=token_rms(active).cpu().tolist(),
                     feature_mean=float(active.float().mean()),
                     feature_std=float(active.float().std(correction=0)),
                     output_projection_sha=tensor_digest(active),
                     pre_calibration_sha=tensor_digest(unscaled))
        return active

    wave, trace = session(WEIGHT, transform_audio=transform, condition_only=condition_only)
    if any(trace[k] != archived["c0"][k] for k in SHARED):
        raise ValueError("Text, original Mel, or source features differ from the baseline")
    if arm in ALIASES and trace["fused_context_sha"] != archived[arm]["fused_context_sha"]:
        raise ValueError(f"{arm} does not match its archived fused context")
    if trace["valid_fused_tokens"] != trace["thinker"][0]["valid_tokens"] + (250 if arm == "c0" else 50):
        raise ValueError(f"{arm} has the wrong active context length")
    return wave, dict(pool=stats, **trace)


def rms_vector(records):
    return torch.tensor([v for row in records for v in row["pool"]["token_rms"]])


@torch.inference_mode()
def calibrate(out):
    rows, protocol = init_protocol(out)
    api = load_model(protocol)
    features = {arm: [] for arm in ALIASES}
    for index, row in enumerate(rows, 1):
        archived = old_case(row)
        session = split_edit_session(api, row)
        for arm in ALIASES:
            _, trace = measure(session, arm, archived, condition_only=True)
            features[arm].append(dict(id=row["id"], pool=trace["pool"]))
        if index % 12 == 0:
            print(f"calibration inputs {index}/{len(rows)}", flush=True)
    c0, c1 = (rms_vector(features[a]) for a in ALIASES)
    scale = median_rms_alignment(c0, c1)
    path = out / "calibration_features.json"
    write(path, features)
    write(out / "calibration.json", dict(deployment=deployment(), manifest_sha=protocol["manifest_sha"], rows=len(rows),
                                        features_sha=digest(path), token_counts={"c0": c0.numel(), "c1": c1.numel()},
                                        median_token_rms={"c0": float(c0.quantile(.5)), "c1": float(c1.quantile(.5))},
                                        global_scale=scale, uses_generation_or_scores=False))
    print(f"frozen global scale {scale:.10f}", flush=True)


def save_case(session, row, out, arm, archived, calibration):
    path = out / "audio" / arm / f"{row['id']}.wav"
    path.parent.mkdir(exist_ok=True, parents=True)
    meta = path.with_suffix(".json")
    scale = calibration["global_scale"] if arm == "c3" else 1.
    if meta.exists():
        saved = read_json(meta)
        if (saved["id"], saved["seed"], saved["global_scale"], saved["wav_sha256"]) != (
                row["id"], row["seed"], scale, digest(path)):
            raise ValueError(f"Invalid saved output: {path}")
        return saved
    wave, trace = measure(session, arm, archived, scale=scale)
    if wave.ndim != 2 or wave.shape[-1] != 483328 or not torch.isfinite(wave).all() or wave.abs().max() <= 1e-8:
        raise ValueError(f"Invalid generated audio: {arm}/{row['id']}")
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, wave.T.numpy(), 44100, subtype="FLOAT")
    tmp.replace(path)
    record = dict(id=row["id"], seed=row["seed"], frames=wave.shape[-1], wav_sha256=digest(path),
                  global_scale=scale, **trace)
    write(meta, record)
    print(arm, row["id"], trace["valid_fused_tokens"], flush=True)
    return record


def locked_calibration(out):
    calibration = read_json(out / "calibration.json")
    if (calibration["deployment"] != deployment() or calibration["features_sha"] != digest(out / "calibration_features.json")
            or calibration["manifest_sha"] != digest(out / "manifest.jsonl")):
        raise ValueError("Calibration inputs or deployment differ")
    return calibration


@torch.inference_mode()
def smoke(out):
    calibration = locked_calibration(out)
    rows = read_manifest(out)
    api = load_model(read_json(out / "inference_protocol.json"))
    row = next(r for r in rows if r["kind"] == "add")
    archived = old_case(row)
    session = split_edit_session(api, row, capture_hidden=True)
    checks = {}
    for arm in ARMS:
        checks[arm] = save_case(session, row, out / "pilot", arm, archived, calibration)
        if arm in ALIASES:
            ref = ARCHIVE / "audio" / ALIASES[arm] / f"{row['id']}.wav"
            pcm, rate = sf.read(ref, dtype="float32")
            new, new_rate = sf.read(out / "pilot/audio" / arm / ref.name, dtype="float32")
            if rate != new_rate or not np.array_equal(pcm, new):
                raise ValueError(f"{arm} failed archived waveform parity")
    if len({checks[a]["valid_fused_tokens"] for a in ARMS[1:]}) != 1:
        raise ValueError("The three 50-token masks differ")
    if checks["c3"]["pool"]["pre_calibration_sha"] != checks["c1"]["pool"]["output_projection_sha"]:
        raise ValueError("C3 did not use the same pooled tokens as C1")
    (out / "audio").mkdir(exist_ok=True)
    for arm, original in ALIASES.items():
        path = out / "audio" / arm
        target = (ARCHIVE / "audio" / original).resolve(strict=True)
        if not path.is_symlink():
            path.symlink_to(target, target_is_directory=True)
        if path.resolve(strict=True) != target:
            raise ValueError("An archived baseline link disagrees with the inference protocol")
    write(out / "condition_checks.json", dict(calibration_sha=digest(out / "calibration.json"),
                                               reference_pcm_equal=True, row=row["id"], arms=checks))
    print("Smoke passed: C0/C1 PCM parity, C2 exact centers and C3 angle/mask parity.", flush=True)


@torch.inference_mode()
def generate(out, shard):
    calibration = locked_calibration(out)
    sha = digest(out / "calibration.json")
    if read_json(out / "condition_checks.json")["calibration_sha"] != sha:
        raise ValueError("Run smoke against the frozen calibration")
    rows = read_manifest(out)[shard::SHARDS]
    api = load_model(read_json(out / "inference_protocol.json"))
    for row in rows:
        archived = old_case(row)
        session = split_edit_session(api, row)
        for arm in ACTIVE:
            save_case(session, row, out, arm, archived, calibration)
    write(out / f"GENERATION_{shard}", dict(ids=[r["id"] for r in rows], calibration_sha=sha, arms=list(ACTIVE),
                                           deployment=deployment(), cuda=os.environ["CUDA_VISIBLE_DEVICES"]))


def score(out):
    from report_split_edit import METRICS, copy_diagnostic
    from score_transfer import bootstrap, score_run

    calibration = locked_calibration(out)
    rows = read_manifest(out)
    sha = digest(out / "calibration.json")
    archive = read_archive()
    for shard in range(SHARDS):
        marker = read_json(out / f"GENERATION_{shard}")
        if (marker["ids"], marker["arms"], marker["deployment"], marker["calibration_sha"]) != (
                [r["id"] for r in rows[shard::SHARDS]], list(ACTIVE), deployment(), sha):
            raise ValueError(f"Invalid shard: {shard}")
    features = read_json(out / "calibration_features.json")
    for arm in ACTIVE:
        features[arm] = [dict(id=row["id"], pool=read_json(out / "audio" / arm / f"{row['id']}.json")["pool"])
                         for row in rows]
    summaries = {}
    for arm, records in features.items():
        vector = rms_vector(records)
        pools = [record["pool"] for record in records]
        summaries[arm] = dict(
            audio_tokens=pools[0]["after"]["tokens"],
            token_rms_quantiles=dict(zip(("p10", "p50", "p90"), np.quantile(vector.numpy(), (.1, .5, .9)).tolist())),
            total_l2_median=float(np.median([v["after"]["l2"] for v in pools])),
            relative_reconstruction_l2_median=float(np.median([v["relative_reconstruction_l2"] for v in pools])),
            expanded_energy_retention_median=float(np.median([v["expanded_energy_retention"] for v in pools])),
            mean_token_cosine_median=float(np.median([v["mean_token_cosine"] for v in pools])))
    c0 = summaries["c0"]["token_rms_quantiles"]["p50"]
    c3 = summaries["c3"]["token_rms_quantiles"]["p50"]
    if not np.isclose(c0, c3, rtol=5e-4):
        raise ValueError(f"Actual C3 median does not match C0: {c3} vs {c0}")
    write(out / "GENERATION_COMPLETE", dict(rows=len(rows), arms=list(ACTIVE), aliases=ALIASES))
    result = score_run(out, "cuda:0", arms=ACTIVE, contrasts=())
    if result["thresholds"] != archive["thresholds"]:
        raise ValueError("Scorer thresholds changed")
    for field in ("metrics", "quality", "detail"):
        for arm, original in ALIASES.items():
            result[field][arm] = archive[field][original]
    result["paired"] = bootstrap(result["detail"], CONTRASTS)
    result["source_copy_check"] = copy_diagnostic(
        out, rows, result, archive, CONTRASTS, active=ACTIVE, aliases=ALIASES)
    result.update(calibration_sha=sha, calibration=calibration, archived_scores_sha=ARCHIVE_SCORE_SHA,
                  feature_summary=summaries, scoring_deployment=deployment())
    write(out / "feature_statistics.json", features)
    write(out / "results.json", result)
    metrics = (*METRICS, ("native", "preserve_embeddings", "未编辑区背景相似度"))
    lines = ["# Audio Edit 时间压缩机制消融", "",
             "| 条件 | " + " | ".join(label for _, _, label in metrics) + " |",
             "|---|" + "---:|" * len(metrics)]
    for arm in ARMS:
        groups = result["metrics"][arm]["groups"]
        values = [groups[kind][key]["mean"] for kind, key, _ in metrics]
        cells = [f"{v:.1%}" if key.endswith("_success") else f"{v:.4f}"
                 for v, (_, key, _) in zip(values, metrics, strict=True)]
        lines.append(f"| {arm.upper()} | " + " | ".join(cells) + " |")
    lines += ["", "[逐样本分数和配对区间](results.json) · [逐样本特征](feature_statistics.json)"]
    (out / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "smoke", "generate", "score"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.phase == "generate":
        if args.shard is None:
            parser.error("generate requires --shard")
        generate(args.out, args.shard)
    else:
        {"calibrate": calibrate, "smoke": smoke, "score": score}[args.phase](args.out)

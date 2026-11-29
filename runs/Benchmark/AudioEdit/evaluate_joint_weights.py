"""Run the archived joint Audio-Text Edit path with each verified DiT."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from evaluate_joint_edit import BASE_SHA, HISTORICAL as A0, MANIFEST_SHA, ROOT as A1, edit_and_trace
from evaluate_split_edit import BASELINE_RESULTS_SHA, deployment, read_json, read_manifest
from evaluate_transfer import ARMS, CONFIG, FloatEdit, digest, load_arm, write


ROOT = Path("runs/Benchmark/output/AudioEdit_joint_weights_v1")
A0_SCORE_SHA = "90fe4a67699ca03311b5817cb851fc2cde43226888f6b4ee96bec473b9fe7841"
A0_PROTOCOL_SHA = "a715dfb3af0c419e7ebdcd1d5c1fa789347399ccf113c300ec42f04bc092723b"
A1_PROTOCOL_SHA = "0cfbbaa5af909780f7c1d044043e3c057893109e0178034acb2fa17cd63544c6"
SHARDS = 3
CONDITION_FIELDS = (
    "mel_source_sha", "mel_source_frames", "mel_projection_sha", "qwen_audio_sha", "qwen_waveform_samples",
    "qwen_projection_sha", "audio_tokens", "audio_feature_frames", "instruction_present", "same_thinker_call",
)


def archives():
    for root, scores, protocol in ((A0, A0_SCORE_SHA, A0_PROTOCOL_SHA), (A1, BASELINE_RESULTS_SHA, A1_PROTOCOL_SHA)):
        if (not (root / "COMPLETE").is_file() or digest(root / "results.json") != scores
                or digest(root / "inference_protocol.json") != protocol or digest(root / "manifest.jsonl") != MANIFEST_SHA):
            raise ValueError(f"Archived protocol, scores or manifest changed: {root}")
    return read_json(A0 / "inference_protocol.json"), read_json(A1 / "inference_protocol.json")


def verify_checkpoints(specs):
    result = {}
    for arm in ARMS:
        spec = specs[arm]
        path = Path(spec["path"])
        info = dict(path=str(path), ok=False)
        result[arm] = info
        try:
            stat = path.stat()
            info.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest(path))
            if (info["bytes"], info["sha256"]) != (spec["bytes"], spec["sha256"]):
                raise ValueError("Checkpoint size or SHA256 differs from archived value")
            if arm != "base":
                contract = spec["contract"]
                if read_json(path.parent / "contract.json") != contract:
                    raise ValueError("Training contract differs from the archived value")
                schedule = Path(contract["schedule"])
                if digest(schedule) != spec["schedule_sha256"]:
                    raise ValueError("Training schedule SHA mismatch")
                with schedule.open(encoding="utf-8") as stream:
                    tasks = Counter(json.loads(line)["task"] for line in stream if line.strip())
                if sum(tasks.values()) != spec["exposure"]:
                    raise ValueError("Training schedule size differs from checkpoint exposure")
                run = path.parent.parent
                inputs = run / "base_inputs.sha256"
                if not inputs.is_file():
                    inputs = run / "inputs.sha256"
                base_sha, config_sha = (line.split()[0] for line in inputs.read_text().splitlines()[:2])
                if (base_sha, config_sha) != (BASE_SHA, digest(CONFIG)):
                    raise ValueError("Training initialization does not match evaluation Base")
                info.update(training_deployment=(run / "DEPLOYED_COMMIT").read_text().strip(),
                            initial_base_sha=base_sha, training_config_sha=config_sha,
                            scheduled_task_counts=dict(tasks), active_task_counts=contract.get("active_task_counts", dict(tasks)),
                            schedule_sha256=spec["schedule_sha256"], exposure=spec["exposure"],
                            optimizer_step=spec["optimizer_step"], contract=contract)
            info["ok"] = True
        except (OSError, ValueError, KeyError) as error:
            info["error"] = str(error)
        print("checkpoint", arm, info["ok"], info.get("error", ""), flush=True)
    return result


def check_wave(path, row):
    meta = read_json(path.with_suffix(".json"))
    wave = sf.info(path)
    if (meta["id"], meta["seed"], meta["frames"], meta["wav_sha256"]) != (
            row["id"], row["seed"], 483328, digest(path)) or (wave.samplerate, wave.frames) != (44100, 483328):
        raise ValueError(f"WAV differs from locked sample protocol: {path}")
    return meta


def check_archive(root, arm, rows, *, joint=False):
    folder = root / "audio" / arm
    try:
        if {p.stem for p in folder.glob("*.wav")} != {r["id"] for r in rows}:
            raise ValueError("Missing or extra waveform IDs")
        for row in rows:
            info = check_wave(folder / f"{row['id']}.wav", row)
            if joint and not (info["same_thinker_call"] and info["instruction_present"] and info["audio_tokens"] > 0):
                raise ValueError(f"Missing A1 evidence: {row['id']}")
        return dict(ok=True, verified_wavs=len(rows))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        return dict(ok=False, error=str(error))


def init(out):
    a0, a1 = archives()
    common = dict(config_sha=digest(CONFIG), sample_rate=44100, input_frames=441000, requested_frames=485100,
                  expected_frames=483328, steps=100, cfg=7, dtype="float16", manifest_sha=MANIFEST_SHA,
                  qwen_snapshot=os.environ.get("QWEN_OMNI_MODEL_PATH"))
    if not common["qwen_snapshot"] or any(archive.get(k) != v for archive in (a0, a1) for k, v in common.items()):
        raise ValueError("Prior generation protocol does not match current protocol")
    if a0["checkpoints"]["base"] != a1["checkpoint"] or a1["checkpoint"]["sha256"] != BASE_SHA:
        raise ValueError("Archived A0 and A1 Base differ")
    rows = read_manifest(A1)
    for row in rows:
        if digest(row["source"]) != row["source_sha256"]:
            raise ValueError(f"Source changed: {row['id']}")
    checks = verify_checkpoints(a0["checkpoints"])
    out.mkdir(exist_ok=True, parents=True)
    write(out / "checkpoint_verification.json", checks)
    if not checks["base"]["ok"]:
        raise ValueError("Base is unavailable; cannot initialize the common model")
    protocol = dict(common, deployment=deployment(), sampler="RF Euler", mode="joint A1", audio_downsample=4,
                    checkpoints=a0["checkpoints"], checkpoint_verification=checks,
                    a0_verified={a: check_archive(A0, a, rows) for a in ARMS},
                    base_a1_verified=check_archive(A1, "a1", rows, joint=True),
                    a0_scores_sha=A0_SCORE_SHA, archived_base_a1_scores_sha=BASELINE_RESULTS_SHA)
    target = out / "inference_protocol.json"
    if target.exists() and protocol != read_json(target):
        raise ValueError("Previously initiated run uses different settings")
    (out / "manifest.jsonl").write_bytes((A1 / "manifest.jsonl").read_bytes())
    write(target, protocol)
    return rows, protocol


def load_base(protocol):
    if (protocol["deployment"] != deployment() or protocol["config_sha"] != digest(CONFIG)
            or protocol["qwen_snapshot"] != os.environ.get("QWEN_OMNI_MODEL_PATH")):
        raise ValueError("Runtime differs from the verified protocol")
    validate_checkpoints_stat(protocol, "base")
    api = FloatEdit(str(CONFIG), protocol["checkpoints"]["base"]["path"], device="cuda:0",
                    conditioner_device="cuda:1", dtype=protocol["dtype"])
    if (api.sample_rate, api.sample_size) != (44100, 485100):
        raise ValueError("Loaded model does not use the locked frame count")
    return api


def validate_checkpoints_stat(protocol, arm):
    record = protocol["checkpoint_verification"][arm]
    stat = Path(record["path"]).stat()
    if not record["ok"] or (stat.st_size, stat.st_mtime_ns) != (record["bytes"], record["mtime_ns"]):
        raise ValueError(f"Checkpoint changed after hash verification: {arm}")


def generate_case(api, row, out, arm, protocol):
    folder = out / "audio" / arm
    folder.mkdir(exist_ok=True, parents=True)
    wav = folder / f"{row['id']}.wav"
    history = read_json(A1 / "audio/a1" / wav.with_suffix(".json").name)
    if digest(row["source"]) != row["source_sha256"]:
        raise ValueError(f"Source changed: {row['id']}")
    model_sha = protocol["checkpoints"][arm]["sha256"]
    if wav.with_suffix(".json").exists():
        saved = check_wave(wav, row)
        if saved["checkpoint_sha256"] != model_sha or any(saved[k] != history[k] for k in CONDITION_FIELDS):
            raise ValueError(f"Existing output condition/weights differ: {wav}")
        return saved
    wave, trace = edit_and_trace(api, row, joint=True)
    if any(trace[k] != history[k] for k in CONDITION_FIELDS):
        raise ValueError(f"Frozen A1 condition differs: {arm}/{row['id']}")
    if wave.ndim != 2 or wave.shape[-1] != 483328 or not torch.isfinite(wave).all() or wave.abs().max() <= 1e-8:
        raise ValueError(f"Invalid audio: {arm}/{row['id']}")
    temp = wav.with_suffix(".tmp.wav")
    sf.write(temp, wave.T.numpy(), 44100, subtype="FLOAT")
    temp.replace(wav)
    result = dict(id=row["id"], seed=row["seed"], frames=wave.shape[-1], wav_sha256=digest(wav),
                  checkpoint_sha256=model_sha, **trace)
    write(wav.with_suffix(".json"), result)
    print(arm, row["id"], trace["audio_tokens"], flush=True)
    return result


@torch.inference_mode()
def smoke(out):
    rows, protocol = init(out)
    api = load_base(protocol)
    parameters = list(api.model.model.named_parameters())
    layout = [(name, list(t.shape), str(t.dtype)) for name, t in parameters]
    write(out / "dit_parameters.json", dict(count=sum(t.numel() for _, t in parameters), tensors=layout))
    picks = {k: next(r for r in rows if r["kind"] == k) for k in ("add", "remove")}
    checks = {}
    for arm in ARMS:
        record = dict(status="unavailable", strict_load=False)
        checks[arm] = record
        try:
            validate_checkpoints_stat(protocol, arm)
            if arm != "base":
                load_arm(api, protocol["checkpoints"][arm])
            record["strict_load"] = True
            record["rows"] = {k: generate_case(api, row, out / "pilot", arm, protocol)
                              for k, row in picks.items() if k == "add" or arm == "base"}
            record["status"] = "passed"
        except (OSError, RuntimeError, AssertionError, ValueError, KeyError) as error:
            record["reason"] = str(error) or type(error).__name__
            print("smoke failed", arm, record["reason"], flush=True)
    base = checks["base"]
    reuse = base["status"] == "passed" and protocol["base_a1_verified"]["ok"]
    if reuse:
        parity = {}
        for row in picks.values():
            name = f"{row['id']}.wav"
            before, fs1 = sf.read(A1 / "audio/a1" / name, dtype="float32")
            after, fs2 = sf.read(out / "pilot/audio/base" / name, dtype="float32")
            parity[row["id"]] = fs1 == fs2 and np.array_equal(before, after)
        base["archive_pcm_parity"] = parity
        reuse = all(parity.values())
    available = [arm for arm, item in checks.items() if item["status"] == "passed"]
    if reuse:
        path = out / "audio/base"
        path.parent.mkdir(exist_ok=True)
        target = (A1 / "audio/a1").resolve(strict=True)
        if not path.is_symlink():
            path.symlink_to(target, target_is_directory=True)
        if path.resolve(strict=True) != target:
            raise ValueError("Unexpected Base archive link")
    write(out / "condition_checks.json", dict(available=available, arms=checks,
                                               reuse_base_a1=reuse, deployment=deployment()))
    if "base" not in available:
        raise ValueError("Base A1 smoke failed")
    print("Smoke passed", available, "reuse Base A1", reuse, flush=True)


@torch.inference_mode()
def generate(out, shard):
    protocol = read_json(out / "inference_protocol.json")
    checks = read_json(out / "condition_checks.json")
    if "base" not in checks["available"] or checks["deployment"] != deployment():
        raise ValueError("Current deployment lacks Base smoke")
    rows = read_manifest(out)[shard::SHARDS]
    arms = [a for a in checks["available"] if not (a == "base" and checks["reuse_base_a1"])]
    if arms:
        api = load_base(protocol)
        for arm in arms:
            validate_checkpoints_stat(protocol, arm)
            if arm != "base":
                load_arm(api, protocol["checkpoints"][arm])
            for row in rows:
                generate_case(api, row, out, arm, protocol)
    write(out / f"GENERATION_{shard}", dict(arms=arms, ids=[r["id"] for r in rows],
                                           deployment=deployment(), cuda=os.environ["CUDA_VISIBLE_DEVICES"]))


def score(out):
    from report_joint_weights import score as score_outputs

    checks = read_json(out / "condition_checks.json")
    protocol = read_json(out / "inference_protocol.json")
    rows = read_manifest(out)
    arms = [a for a in checks["available"] if not (a == "base" and checks["reuse_base_a1"])]
    for shard in range(SHARDS):
        mark = read_json(out / f"GENERATION_{shard}")
        if (mark["ids"], mark["arms"], mark["deployment"]) != (
                [r["id"] for r in rows[shard::SHARDS]], arms, deployment()):
            raise ValueError(f"Incomplete shard {shard}")
    scored = tuple(arms or ["base"])
    write(out / "GENERATION_COMPLETE", dict(rows=len(rows), arms=list(scored), available=checks["available"],
                                             reused_base_a1=checks["reuse_base_a1"]))
    archives()
    score_outputs(out, rows, checks, protocol, read_json(A0 / "results.json"), read_json(A1 / "results.json"), scored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "generate", "score"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.phase == "generate":
        if args.shard is None:
            parser.error("generate requires --shard")
        generate(args.out, args.shard)
    else:
        {"smoke": smoke, "score": score}[args.phase](args.out)

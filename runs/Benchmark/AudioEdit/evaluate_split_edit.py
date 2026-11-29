"""Evaluate independent Qwen audio/text conditioning without updating weights."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import resample

from audio_omni.prompts import build_reconstruct_prompt
from reca_audio.train.conditioning import _apply_bottleneck

from evaluate_joint_edit import BASE_SHA, MANIFEST_SHA, ROOT as JOINT, tensor_digest
from evaluate_transfer import CONFIG, FloatEdit, digest, edit, write


ROOT = Path("runs/Benchmark/output/AudioEdit_split_qwen_v1")
BASELINE_RESULTS_SHA = "fe6c8b347a2ce5b2b7bd3423cfe28106c2631d5768eb8181a294b41f4362c7c8"
WEIGHTS = {"l0": 0.0, "l025": 0.25, "l05": 0.5, "l1": 1.0}
ACTIVE = tuple(arm for arm, weight in WEIGHTS.items() if weight)
MEL_KEYS = ("mel_source_sha", "mel_projection_sha", "mel_mask_sha")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_manifest(out):
    manifest = out / "manifest.jsonl"
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("Unexpected edit manifest")
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    if len(rows) != 120 or len({row["id"] for row in rows}) != 120:
        raise ValueError("Unexpected manifest cardinality")
    return rows


def deployment():
    return Path("DEPLOYED_COMMIT").read_text().strip()


def baseline_results():
    if not (JOINT / "COMPLETE").is_file() or digest(JOINT / "results.json") != BASELINE_RESULTS_SHA:
        raise ValueError("A0/A1 baseline is incomplete or differs from its archive")
    return read_json(JOINT / "results.json")


def tensor_stats(tokens):
    values = tokens.float()
    if not values.numel() or not torch.isfinite(values).all():
        raise ValueError("Empty or nonfinite condition tokens")
    rms = values.square().mean(dim=-1).sqrt()
    return dict(shape=list(values.shape), dtype=str(tokens.dtype), rms=float(values.square().mean().sqrt()),
                mean=float(values.mean()), std=float(values.std(correction=0)),
                token_rms_min=float(rms.min()), token_rms_max=float(rms.max()))


def packed_length(mask):
    length = int(mask.sum())
    if (mask.ndim != 2 or mask.shape[0] != 1 or not length
            or not mask[0, :length].all() or mask[0, length:].any()):
        raise ValueError("Expected one right-padded OmniConditioner mask")
    return length


def splice(text, text_mask, audio, weight):
    n_text = packed_length(text_mask)
    if (text.shape[:2] != text_mask.shape or text.ndim != 3 or audio.ndim != 2
            or text.shape[-1] != audio.shape[-1] or text.device != audio.device or text.dtype != audio.dtype):
        raise ValueError("Incompatible text and audio embeddings")
    if not weight:
        return text, text_mask
    end = n_text + len(audio)
    if not len(audio) or end > text.shape[1]:
        raise ValueError("Audio tokens do not fit in the original right padding")
    out, mask = text.clone(), text_mask.clone()
    out[0, n_text:end] = audio * weight
    mask[0, n_text:end] = True
    return out, mask


@contextmanager
def thinker_trace(omni, row, capture_hidden):
    tokenizer = omni.processor.tokenizer
    audio_id = tokenizer.convert_tokens_to_ids("<|AUDIO|>")
    if not isinstance(audio_id, int) or tokenizer.convert_ids_to_tokens(audio_id) != "<|AUDIO|>":
        raise ValueError("Missing Qwen audio payload token")
    calls = []

    def observe(_module, _args, kwargs, output):
        valid = kwargs["attention_mask"][0].bool()
        ids = kwargs["input_ids"][0, valid]
        audio = ids == audio_id
        frames = kwargs.get("feature_attention_mask")
        features = kwargs.get("input_features")
        decoded = tokenizer.decode(ids.tolist(), skip_special_tokens=True)
        samples = dict(valid_tokens=len(ids), audio_tokens=int(audio.sum()),
                       feature_frames=int(frames.sum()) if frames is not None else 0,
                       feature_shape=list(features.shape) if features is not None else None,
                       instruction_present=" ".join(row["instruction"].split()) in " ".join(decoded.split()),
                       payload_mask=audio)
        if capture_hidden:
            hidden = output.hidden_states[omni.layer_idx][0, valid]
            samples["thinker_hidden"] = tensor_stats(hidden[audio] if audio.any() else hidden)
        calls.append(samples)

    hook = omni.model.thinker.register_forward_hook(observe, with_kwargs=True)
    try:
        yield calls
    finally:
        hook.remove()


def split_edit_session(api, row, *, capture_hidden=False):
    """Reuse the native conditioning and one audio payload across a row's edit variants."""
    conditioner = api.model.conditioner
    omni = conditioner.conditioners["omni_prompt"]
    if getattr(omni, "zip_features", False):
        raise ValueError("This ablation requires individually addressable OmniConditioner tokens")
    original = conditioner.forward
    prepared = None

    def prepare(metadata, device, include_audio):
        evidence = dict(hidden_layer=omni.layer_idx)
        with thinker_trace(omni, row, capture_hidden) as calls:
            (native,) = metadata
            prompt = native["omni_prompt"]
            if (native["text_prompt"] != row["instruction"] or prompt["audio_prompt"] is not None
                    or "reca_audio_pool_width" in prompt):
                raise ValueError("Expected native text-only Edit prompt")
            unfiltered = native["audio_input_prompt"]["audio_input_wav"]
            output = original(metadata, device)
            text, text_mask = output["omni_prompt"]
            mel, mel_mask = output["audio_input_prompt"]
            n_text = packed_length(text_mask)
            if len(calls) != 1 or calls[0]["audio_tokens"] or not calls[0]["instruction_present"]:
                raise ValueError("Native text did not reach Thinker independently")
            if n_text != calls[0]["valid_tokens"]:
                raise ValueError("Native text positions do not match its projected mask")
            evidence.update(mel_source_sha=tensor_digest(unfiltered), mel_projection_sha=tensor_digest(mel),
                            mel_mask_sha=tensor_digest(mel_mask), text_projection_sha=tensor_digest(text),
                            projected_text=tensor_stats(text[0, :n_text]), conditioning_shape=list(text.shape),
                            valid_fused_tokens=n_text, position_strategy="independent Thinker positions")
            audio = None
            if include_audio:
                wave = _apply_bottleneck(resample(unfiltered.detach().cpu(), 44100, 16000), downsample=4)
                if wave.numel() != 160000 or not torch.isfinite(wave).all() or wave.abs().max() <= 1e-8:
                    raise ValueError(f"Invalid 4x low-pass waveform for {row['id']}")
                separate = dict(text_prompt=build_reconstruct_prompt(), audio_prompt=wave.numpy(), video_prompt=None)
                projected, audio_mask = omni([separate], device)
                if len(calls) != 2 or calls[1]["instruction_present"] or not calls[1]["feature_frames"]:
                    raise ValueError("Audio route did not use its own Qwen prompt and waveform")
                n_audio = packed_length(audio_mask)
                if n_audio != calls[1]["valid_tokens"] or not calls[1]["audio_tokens"]:
                    raise ValueError("Audio payload positions do not match its projected mask")
                audio = projected[0, :n_audio][calls[1]["payload_mask"]]
                evidence.update(qwen_audio_sha=tensor_digest(wave), audio_projection_sha=tensor_digest(audio),
                                projected_audio=tensor_stats(audio))
        evidence["thinker"] = [{k: v for k, v in call.items() if k != "payload_mask"} for call in calls]
        return output, audio, evidence

    def generate(weight, *, transform_audio=None, condition_only=False):
        trace = {}

        def condition(metadata, device):
            nonlocal prepared
            if prepared is None:
                prepared = prepare(metadata, device, include_audio=bool(weight))
            output, audio, shared = prepared
            trace.update(shared, weight=weight)
            if not weight:
                if audio is not None:
                    raise ValueError("Use a separate native text session for λ=0")
                return output
            if audio is None:
                raise ValueError("Audio variants require an audio-enabled session")
            active = audio if transform_audio is None else transform_audio(audio)
            text, text_mask = output["omni_prompt"]
            fused, mask = splice(text, text_mask, active, weight)
            n_text = shared["valid_fused_tokens"]
            end = n_text + len(active)
            native_prefix = text[0, :n_text]
            if packed_length(mask) != end or not torch.equal(fused[0, :n_text], native_prefix):
                raise ValueError("Fusion disturbed the native text prefix or the context mask")
            trace.update(fused_context_sha=tensor_digest(fused), valid_fused_tokens=end,
                         scaled_audio=tensor_stats(fused[0, n_text:end]),
                         pooled_projected_cosine=float(torch.nn.functional.cosine_similarity(
                             native_prefix.float().mean(0), active.float().mean(0), dim=0)))
            return dict(output, omni_prompt=(fused, mask))

        if condition_only:
            def capture(_model, *, conditioning, conditioner_device, **_):
                condition(conditioning, conditioner_device)
                return torch.empty((1, 1, 0))

            with patch("audio_omni.api.generate_diffusion_cond", side_effect=capture), patch(
                    "evaluate_transfer.generate_diffusion_cond", side_effect=capture):
                edit(api, row, steps=100)
            wave = None
        else:
            with patch.object(conditioner, "forward", side_effect=condition):
                wave = edit(api, row, steps=100)
        if not trace:
            raise ValueError("Edit did not consume the prepared conditions")
        return wave, trace

    return generate


def edit_and_trace(api, row, weight, *, capture_hidden=False):
    return split_edit_session(api, row, capture_hidden=capture_hidden)(weight)


def generate_case(api, row, root, arm, *, capture_hidden=False):
    folder = root / "audio" / arm
    folder.mkdir(parents=True, exist_ok=True)
    wav = folder / f"{row['id']}.wav"
    meta = wav.with_suffix(".json")
    if digest(row["source"]) != row["source_sha256"]:
        raise ValueError(f"Source changed: {row['id']}")
    if meta.exists():
        record = read_json(meta)
        if (record["id"], record["seed"], record["weight"], record["wav_sha256"]) != (
                row["id"], row["seed"], WEIGHTS[arm], digest(wav)):
            raise ValueError(f"Generated artifact disagrees with the protocol: {wav}")
        return record
    wave, evidence = edit_and_trace(api, row, WEIGHTS[arm], capture_hidden=capture_hidden)
    if wave.ndim != 2 or wave.shape[-1] != 483328 or not torch.isfinite(wave).all() or wave.abs().max() <= 1e-8:
        raise ValueError(f"Invalid generated waveform: {arm}/{row['id']}")
    tmp = wav.with_suffix(".tmp.wav")
    sf.write(tmp, wave.T.numpy(), 44100, subtype="FLOAT")
    tmp.replace(wav)
    record = dict(id=row["id"], seed=row["seed"], frames=wave.shape[-1], wav_sha256=digest(wav), **evidence)
    write(meta, record)
    print(arm, row["id"], evidence["valid_fused_tokens"], flush=True)
    return record


def link_baselines(out):
    (out / "audio").mkdir(exist_ok=True)
    for arm, archive in (("a0", "a0"), ("a1", "a1"), ("l0", "a0")):
        link = out / "audio" / arm
        destination = (JOINT / "audio" / archive).resolve(strict=True)
        if not link.is_symlink():
            link.symlink_to(destination, target_is_directory=True)
        if link.resolve(strict=True) != destination:
            raise ValueError(f"Archive link disagrees with protocol: {link}")


def init_protocol(out):
    baseline_results()
    prior = read_json(JOINT / "inference_protocol.json")
    shared = dict(config_sha=digest(CONFIG), sample_rate=44100, input_frames=441000, requested_frames=485100,
                  expected_frames=483328, steps=100, cfg=7, dtype="float16", manifest_sha=MANIFEST_SHA,
                  qwen_snapshot=os.environ.get("QWEN_OMNI_MODEL_PATH"))
    if not shared["qwen_snapshot"] or any(prior.get(k) != v for k, v in shared.items()):
        raise ValueError("Historical edit protocol differs")
    base = prior["checkpoint"]
    if base["sha256"] != BASE_SHA or digest(base["path"]) != BASE_SHA:
        raise ValueError("Unexpected Base weights")
    protocol = dict(shared, checkpoint=base, sampler="RF Euler", weights=WEIGHTS, audio_downsample=4,
                    audio_prompt=build_reconstruct_prompt(), audio_selection="audio payload tokens only",
                    fusion_stage="after frozen OmniConditioner RMSNorm and projection",
                    zero_weight="omit audio tokens and reuse A0 after waveform parity check",
                    archive=str(JOINT), archive_results_sha=BASELINE_RESULTS_SHA, deployment=deployment())
    out.mkdir(parents=True, exist_ok=True)
    path = out / "inference_protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Cannot mix inference protocols in the same output directory")
    if not (out / "manifest.jsonl").exists():
        (out / "manifest.jsonl").write_bytes((JOINT / "manifest.jsonl").read_bytes())
    rows = read_manifest(out)
    write(path, protocol)
    return rows, protocol


def load_model(protocol):
    if (protocol["deployment"] != deployment() or protocol["config_sha"] != digest(CONFIG)
            or protocol["qwen_snapshot"] != os.environ.get("QWEN_OMNI_MODEL_PATH")
            or protocol["weights"] != WEIGHTS):
        raise ValueError("Current deployment differs from the smoke-tested protocol")
    return FloatEdit(str(CONFIG), protocol["checkpoint"]["path"], device="cuda:0",
                     conditioner_device="cuda:1", dtype=protocol["dtype"])


@torch.inference_mode()
def smoke(out):
    rows, protocol = init_protocol(out)
    group = next(row["group"] for row in rows if row["kind"] == "swap_instruction")
    chosen = {kind: next(row for row in rows if row["group"] == group and row["kind"] == kind)
              for kind in ("add", "remove", "swap_instruction", "swap_source")}
    trace = {}
    api = load_model(protocol)
    for kind, row in chosen.items():
        arms = tuple(WEIGHTS) if kind == "add" else ("l0", "l05")
        records = {arm: generate_case(api, row, out / "pilot", arm, capture_hidden=True) for arm in arms}
        name = f"{row['id']}.wav"
        archive, sr = sf.read(JOINT / "audio/a0" / name, dtype="float32")
        generated, new_sr = sf.read(out / "pilot/audio/l0" / name, dtype="float32")
        if sr != new_sr or not np.array_equal(archive, generated):
            raise ValueError(f"λ=0 failed A0 PCM parity: {row['id']}")
        for arm, record in records.items():
            if any(record[k] != records["l0"][k] for k in (*MEL_KEYS, "text_projection_sha")):
                raise ValueError(f"Audio fusion disturbed native Edit: {arm}/{row['id']}")
        trace[kind] = dict(id=row["id"], l0_matches_a0_pcm=True, arms=records)
    anchor = trace["add"]["arms"]
    stable, instruction, source = (trace[k]["arms"]["l05"] for k in ("add", "swap_instruction", "swap_source"))
    if not (stable["audio_projection_sha"] == instruction["audio_projection_sha"] != source["audio_projection_sha"]
            and stable["text_projection_sha"] != instruction["text_projection_sha"]
            and stable["text_projection_sha"] == source["text_projection_sha"]
            and stable["mel_projection_sha"] == instruction["mel_projection_sha"] != source["mel_projection_sha"]
            and len({anchor[a]["fused_context_sha"] for a in ACTIVE}) == len(ACTIVE)):
        raise ValueError("Failed to isolate text, audio and Mel inputs under paired interventions")
    link_baselines(out)
    write(out / "condition_checks.json", dict(rows=trace, reused_l0=True))
    print("Smoke passed: four exact A0 comparisons and independent text/audio/Mel intervention", flush=True)


@torch.inference_mode()
def generate(out, arm):
    if not read_json(out / "condition_checks.json")["reused_l0"]:
        raise ValueError("Smoke has not passed")
    rows = read_manifest(out)
    api = load_model(read_json(out / "inference_protocol.json"))
    for row in rows:
        destination = out / "audio" / arm / f"{row['id']}.wav"
        pilot = out / "pilot/audio" / arm / destination.name
        if pilot.is_file() and not destination.with_suffix(".json").exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(pilot, destination)
            copy2(pilot.with_suffix(".json"), destination.with_suffix(".json"))
        generate_case(api, row, out, arm)
    write(out / f"GENERATION_{arm}", dict(arm=arm, rows=len(rows), cuda=os.environ["CUDA_VISIBLE_DEVICES"],
                                          deployment=deployment()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "generate", "score"))
    parser.add_argument("--arm", choices=ACTIVE)
    parser.add_argument("--out", type=Path, default=ROOT)
    arguments = parser.parse_args()
    if arguments.phase == "smoke":
        smoke(arguments.out)
    elif arguments.phase == "generate":
        if arguments.arm is None:
            parser.error("generate requires --arm")
        generate(arguments.out, arguments.arm)
    else:
        from report_split_edit import score
        score(arguments.out)

"""Frozen, manifest-driven UniAudio representation and teacher-forcing diagnostics."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from prepare_base_data import SEED, file_sha, jsonl
from run_base_stage import key, load_generator, load_tokens, published_metadata_types, write_json


REVISION = "dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c"
PROMPTS = {"sound": "text-to-audio generation", "music": "text-to-music generation"}
TEXT_STREAM = 8
CONDITIONS = ("joint", "caption", "reason", "null", "wrong_caption", "wrong_reason",
              "shuffle_reason", "local_mask", "spread_mask", "registered_reason")


def audio_frames(frames):
    tokens = F.pad(frames.long(), (0, 1))
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[:, :TEXT_STREAM] = True
    return tokens, mask


def boundary(value):
    return torch.full((1, TEXT_STREAM), value, dtype=torch.long)


def audio_segment(frames, bos, eos, offset=0):
    framed = torch.cat((boundary(bos), frames, boundary(eos))) + offset
    return audio_frames(framed)


def compose(parts):
    return tuple(torch.cat(items, dim=0) for items in zip(*parts, strict=True))


def token_indices(source_length, target_length):
    return ((torch.arange(target_length) * 2 + 1) * source_length // (2 * target_length)).long()


def donor_for(row, rows, field):
    candidates = [item for item in rows if item["domain"] == row["domain"]
                  and item["source_group"] != row["source_group"]
                  and (field != "caption_tokens" or item["caption"] != row["caption"])]
    length = len(row[field])
    return min(candidates, key=lambda item: (abs(len(item[field]) - length),
               hashlib.sha256(f"{SEED}:{field}:{row['id']}:{item['id']}".encode()).digest()))


def pack(row, mode, cfg, text_prefix, donors):
    caption, caption_mask = (part.clone() for part in text_prefix)
    caption_positions = slice(len(caption) - len(row["caption_tokens"]) - 1, len(caption) - 1)
    if mode in ("reason", "null"):
        caption_mask[caption_positions] = False
    if mode == "wrong_caption":
        wrong = donors["caption_tokens"]["caption_tokens"]
        caption[caption_positions, TEXT_STREAM] = wrong[token_indices(len(wrong), len(row["caption_tokens"]))]

    reason = row["reason"]
    length = len(reason)
    if mode == "wrong_reason":
        wrong = donors["reason"]["reason"]
        reason = wrong[token_indices(len(wrong), length)]
    if mode == "shuffle_reason":
        permutation = torch.randperm(length, generator=torch.Generator().manual_seed(row["seed"]))
        if torch.equal(permutation, torch.arange(length)):
            permutation = permutation.roll(1)
        reason = reason[permutation]
    reason_frames, reason_mask = audio_segment(reason, cfg.reason_bos, cfg.reason_eos)
    if mode in ("caption", "null"):
        reason_mask[1:-1] = False
    if mode in ("local_mask", "spread_mask"):
        count = max(1, length // 4)
        if mode == "local_mask":
            indices = torch.arange(count) + (length - count) // 2
        else:
            indices = token_indices(length, count)
        reason_mask[indices + 1] = False

    recon = audio_segment(row["reconstruction"], cfg.semantic_bos, cfg.semantic_eos, cfg.audio_reason_card)
    parts = [(reason_frames, reason_mask), recon]
    if mode != "registered_reason":
        parts.insert(0, (caption, caption_mask))
    tokens, mask = compose(parts)
    first = len(tokens) - len(row["reconstruction"]) - 1
    return tokens, mask, first


def routed_states(model, tokens, mask):
    """Same embeddings, expert routing and causal backbone as Model_stage3.forward."""
    dtype = next(model.parameters()).dtype
    mask_audio = mask[..., :TEXT_STREAM].unsqueeze(-1).to(dtype)
    audio_mask = mask_audio[..., 0, :]
    text_mask = mask[..., -1:].to(dtype)
    audio = (model._embed_audio_tokens(tokens) * mask_audio).sum(dim=2)
    text = model.backbone.transformer.wte(tokens[..., -1])
    understanding = model.audio_understanding_expert(audio)
    backbone_input = understanding * audio_mask + text * text_mask
    backbone = model.backbone(backbone_input)
    generation_input = backbone * audio_mask
    generation_expert = model.audio_generation_expert(generation_input)
    routed = generation_expert * audio_mask + backbone * text_mask
    return dict(embedding=audio + text * text_mask, understanding=understanding,
                backbone_input=backbone_input, backbone_final=backbone,
                generation_input=generation_input, routed=routed)


def condition_forward(model, packed, device):
    tokens, mask, first = packed
    tokens, mask = tokens[None].to(device), mask[None].to(device)
    states = routed_states(model, tokens[:, :-1], mask[:, :-1])
    target = tokens[:, first:-1, :TEXT_STREAM].contiguous()
    positions = slice(first - 1, -1)
    history = model._embed_local_audio(target[..., :-1].contiguous())[0]
    predictor = states["routed"][0, positions]
    local = model.projection(torch.cat((predictor.unsqueeze(1), history), dim=1))
    decoded = model.decoder(local)
    logits = torch.einsum("bsd,sdv->bsv", decoded, model.audio_head).float()
    return (target[0], logits, {"backbone": states["backbone_final"][0, positions],
                               "generation_input": states["generation_input"][0, positions],
                               "decoder_seed": local[:, 0]})


def native_check(model, packed, device):
    tokens, mask, first = packed
    t, m = tokens[None].to(device), mask[None].to(device)
    loss = torch.zeros_like(m)
    loss[:, first:-1, :TEXT_STREAM] = True
    _, full_logits, labels, _ = model(t[:, :-1], t[:, 1:, :TEXT_STREAM].contiguous(), m, loss)
    output_positions = torch.where(m[0, 1:, 0])[0]
    select = (output_positions >= first - 1) & (output_positions < len(tokens) - 2)
    target, logits, _ = condition_forward(model, packed, device)
    if not torch.equal(target, labels[select]):
        raise ValueError("Native and diagnostic targets differ")
    torch.testing.assert_close(logits, full_logits[select].float(), rtol=0.02, atol=0.05)
    future = tokens.clone()
    offset = model.config.audio_reason_vocab_size
    future[-2, :TEXT_STREAM] = (future[-2, :TEXT_STREAM] - offset + 1) % 8192 + offset
    _, disturbed, _ = condition_forward(model, (future, mask, first), device)
    torch.testing.assert_close(logits[:-1], disturbed[:-1], rtol=0, atol=0.001)
    return dict(native_max_abs=float((logits - full_logits[select]).abs().max()),
                causal_max_abs=float((logits[:-1] - disturbed[:-1]).abs().max()))


def representation(model, row, mode, cfg, text_prefix, device):
    prefix, mask = text_prefix
    header = (prefix[:-len(row["caption_tokens"]) - 2], mask[:-len(row["caption_tokens"]) - 2])
    if mode == "caption":
        modality = (prefix[len(header[0]):], mask[len(header[0]):])
    elif mode == "reason":
        modality = audio_segment(row["reason"], cfg.reason_bos, cfg.reason_eos)
    else:
        modality = audio_segment(row["reconstruction"], cfg.semantic_bos, cfg.semantic_eos, cfg.audio_reason_card)
    tokens, mask = compose((header, modality, audio_frames(boundary(cfg.semantic_bos + cfg.audio_reason_card))))
    span = slice(len(header[0]) + 1, -2)
    layers = {}
    handles = []

    def capture(name):
        def hook(_module, _args, output):
            layers[name] = output[0, span].float().mean(0)
        return hook

    for i, block in enumerate(model.backbone.transformer.h, 1):
        handles.append(block.register_forward_hook(capture(f"backbone_{i:02d}")))
    try:
        state = routed_states(model, tokens[None].to(device), mask[None].to(device))
    finally:
        for handle in handles:
            handle.remove()
    for name in ("embedding", "backbone_input", "backbone_final"):
        layers[name] = state[name][0, span].float().mean(0)
    if mode != "caption":
        layers["understanding_expert"] = state["understanding"][0, span].float().mean(0)
    layers["decoder_seed_pool"] = model.projection(state["routed"][0, span]).float().mean(0)
    layers["decoder_seed_anchor"] = model.projection(state["routed"][0, -1]).float()
    return {name: value.cpu().numpy().astype(np.float16) for name, value in layers.items()}


def jensen_shannon(logp, logq):
    midpoint = torch.logaddexp(logp, logq) - np.log(2)
    return ((logp.exp() * (logp - midpoint)).sum(-1) + (logq.exp() * (logq - midpoint)).sum(-1)) / 2


def condition_metrics(model, row, cfg, prefix, donors, device, check):
    baselines, packed_joint, metrics = {}, None, {}
    offset = cfg.audio_reason_card
    for mode in CONDITIONS:
        packed = pack(row, mode, cfg, prefix, donors)
        if mode == "joint":
            packed_joint = packed
        elif mode != "registered_reason" and (packed[2] != packed_joint[2]
                or not torch.equal(packed[0][packed[2]:], packed_joint[0][packed_joint[2]:])):
            raise ValueError(f"Nonidentical teacher-forcing history: {row['id']}/{mode}")
        target, logits, hidden = condition_forward(model, packed, device)
        full_nll = logits.logsumexp(-1) - logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        logp = logits[..., offset:].log_softmax(-1)
        nll = -logp.gather(-1, (target - offset).unsqueeze(-1)).squeeze(-1)
        if mode in ("joint", "caption"):
            baselines[mode] = (logp, hidden)
        reference = ("caption" if mode == "reason" else "joint")
        base_logp, base_hidden = baselines[reference]
        js = jensen_shannon(logp, base_logp)
        cosines = {name: F.cosine_similarity(value.float(), base_hidden[name].float(), dim=-1).cpu().tolist()
                   for name, value in hidden.items()}
        if any(not torch.isfinite(value).all() for value in (full_nll, nll, js)):
            raise ValueError(f"Nonfinite metrics for {row['id']}/{mode}")
        metrics[mode] = dict(prediction_first=packed[2]-1, js_reference=reference,
                             nll_by_codebook=nll.mean(0).cpu().tolist(), nll_by_frame=nll.mean(1).cpu().tolist(),
                             full_nll_by_frame=full_nll.mean(1).cpu().tolist(), js_by_frame=js.mean(1).cpu().tolist(),
                             cosine_by_frame=cosines)
        if mode == "reason":
            metrics[mode]["js_to_joint_by_frame"] = jensen_shannon(logp, baselines["joint"][0]).mean(1).cpu().tolist()
            metrics[mode]["cosine_to_joint_by_frame"] = {
                name: F.cosine_similarity(value.float(), baselines["joint"][1][name].float(), dim=-1).cpu().tolist()
                for name, value in hidden.items()}
    checks = native_check(model, packed_joint, device) if check else None
    return metrics, checks


def load_rows(args, tokenizer, audit):
    rows = jsonl(args.manifest)
    entries = {}
    for shard in sorted(args.cache.glob("shard_*/protocol.json")):
        protocol = json.loads(shard.read_text())
        if protocol["weight_sha256"] != audit["codec_sha256"] or protocol["stage"] != "encode":
            raise ValueError(f"Unexpected cache codec or stage in {shard}")
        source = Path(protocol["manifest"])
        if file_sha(source) != protocol["manifest_sha256"]:
            raise ValueError(f"Cache manifest changed: {source}")
        expected = {row["id"]: row for row in jsonl(source)}
        results = jsonl(shard.with_name("results.jsonl"))
        if len(results) != len(expected) or {r["id"] for r in results} != expected.keys():
            raise ValueError(f"Cache coverage mismatch: {shard}")
        for result in results:
            if result["status"] != "ok" or result["id"] in entries:
                raise ValueError(f"Failed or duplicated codec entry: {result['id']}")
            entries[result["id"]] = (shard.parent / "tokens", expected[result["id"]], result)
    if {row["id"] for row in rows} != entries.keys() or len(rows) != 160:
        raise ValueError("Expected a complete 160-row frozen development cache")
    for row in rows:
        directory, source, result = entries[row["id"]]
        if row["audio_sha256"] != source["audio_sha256"] or file_sha(Path(row["audio"])) != row["audio_sha256"]:
            raise ValueError(f"Source digest mismatch: {row['id']}")
        stem = key(row["id"])
        reason, reconstruction = load_tokens(torch, directory, stem)
        for name, value, limit in (("reason", reason, 4096), ("semantic", reconstruction, 8192)):
            if (tuple(value.shape) != (8, result["token_frames"][name]) or value.is_floating_point()
                    or value.shape[1] < 2 or int(value.min()) < 0 or int(value.max()) >= limit):
                raise ValueError(f"Unexpected {name} stream: {row['id']}")
        row.update(reason=reason.T.contiguous(), reconstruction=reconstruction.T.contiguous(),
                   caption_tokens=torch.tensor(tokenizer.tokenize(row["caption"]), dtype=torch.long),
                   seed=int.from_bytes(hashlib.sha256(f"{SEED}:{row['id']}".encode()).digest()[:4], "big"),
                   reason_sha256=file_sha(directory / f"{stem}_reason.pt"),
                   reconstruction_sha256=file_sha(directory / f"{stem}_semantic.pt"))
    return rows


def run(args):
    import subprocess

    rev = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise ValueError(f"Unexpected upstream commit {rev}")
    receipt = args.checkpoint.with_name("sha256.log")
    weights = {name: sha for sha, name in (line.split("  ", 1) for line in receipt.read_text().splitlines())}
    script = globals().get("__file__")
    script_sha = file_sha(Path(script)) if script else os.environ.get("UNIAUDIO_DIAG_SHA256")
    audit = dict(upstream_commit=rev, checkpoint=str(args.checkpoint), checkpoint_sha256=weights[args.checkpoint.name],
                 codec_sha256="bbbf67435108466f7f36fd098238372148d5cb8d4e10e615a6ed83da1f1a9f45",
                 manifest_sha256=file_sha(args.manifest), frozen_development_sha256=(args.cache / "source.sha256").read_text().strip(),
                 config_sha256=file_sha(args.config), seed=SEED, precision="float16", prompts=PROMPTS, conditions=CONDITIONS,
                 smoke_per_domain=args.smoke_per_domain, torch=torch.__version__, script_sha256=script_sha)
    sys.path.insert(0, str(args.upstream))
    import multi_task_inference as native
    from tools.tokenizer.Text2ID.text_tokenizer import TextTokenizer

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("Expected a V100")
    torch.cuda.reset_peak_memory_stats()
    args.out.mkdir(exist_ok=False, parents=True)
    write_json(args.out / "protocol.json", audit)
    init = time.perf_counter()
    tokenizer = TextTokenizer(checkpoint_dir=str(args.upstream / "tools/tokenizer/Text2ID/llama3_2_tokenizer"))
    load_args = SimpleNamespace(llm_train_config=str(args.config), resume=str(args.checkpoint), rank=0, exp_dir=None, seed=SEED)
    with torch.serialization.safe_globals(published_metadata_types()):
        cfg, model, device = native._load_config_and_llm(load_args)
    model = model.half().eval().requires_grad_(False)
    initialized = time.perf_counter()
    generators = {}
    for domain, task in (("sound", "TTA"), ("music", "TTM")):
        cls = load_generator(native, task, ar_only_imports=True)
        generator = cls.__new__(cls)
        generator.parallel_number, generator.empty_token = cfg.parallel_number, 0
        generator.special_token_dict = generator.get_special_token()
        prompt = native._get_prompt_tensor(SimpleNamespace(prompt_text=PROMPTS[domain], prompt_json=None), tokenizer, task)
        generators[domain] = generator, prompt
    rows = load_rows(args, tokenizer, audit)
    selected = rows
    if args.smoke_per_domain:
        selected = [row for domain in PROMPTS for row in [r for r in rows if r["domain"] == domain][:args.smoke_per_domain]]
    vectors = {}
    started = time.perf_counter()
    with torch.inference_mode(), (args.out / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for row in selected:
            start = time.perf_counter()
            generator, prompt = generators[row["domain"]]
            prefix, mask = generator.prepare_AudioGen_task(prompt, row["caption_tokens"])
            prefix = (prefix, mask.bool())
            donors = {name: donor_for(row, rows, name) for name in ("caption_tokens", "reason")}
            for mode in ("caption", "reason", "reconstruction"):
                for layer, value in representation(model, row, mode, cfg, prefix, device).items():
                    vectors.setdefault(f"{mode}/{layer}", []).append(value)
            metrics, checks = condition_metrics(model, row, cfg, prefix, donors, device,
                                                 bool(args.smoke_per_domain))
            metadata = {name: row[name] for name in ("id", "domain", "caption", "source_group", "audio_sha256",
                                                     "seed", "reason_sha256", "reconstruction_sha256")}
            metadata.update(lengths={name: len(row[name]) for name in ("caption_tokens", "reason", "reconstruction")},
                            donors={name: {"id": item["id"], "frames": len(item[name])} for name, item in donors.items()},
                            conditions=metrics, checks=checks, seconds=time.perf_counter()-start)
            stream.write(json.dumps(metadata, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(row["id"], row["domain"], f"{metadata['seconds']:.2f}s", flush=True)
    np.savez_compressed(args.out / "representations.npz", **{name: np.stack(items) for name, items in vectors.items()})
    write_json(args.out / "summary.json", dict(rows=len(selected), seconds=time.perf_counter()-started,
               load_seconds=initialized-init, gpu=torch.cuda.get_device_name(),
               peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
               samples_sha256=file_sha(args.out / "samples.jsonl"),
               representations_sha256=file_sha(args.out / "representations.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("upstream", "checkpoint", "config", "manifest", "cache", "out"):
        parser.add_argument(f"--{field}", type=lambda v: Path(v).resolve(), required=True)
    parser.add_argument("--smoke-per-domain", type=int, default=0)
    run(parser.parse_args())

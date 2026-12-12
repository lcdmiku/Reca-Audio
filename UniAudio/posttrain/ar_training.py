"""Masked UniAudio next-frame training and resumable parameter deltas."""

import math
import os
import tempfile

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


CODEBOOKS = 8
REASON_VOCAB = 4096
RECONSTRUCTION_VOCAB = 8192
STAGES = ("reason", "reconstruction")


def _audio_segment(frames, bos, eos, offset, vocab):
    if frames.ndim != 2 or frames.shape[1] != CODEBOOKS or not len(frames) or frames.dtype != torch.long:
        raise ValueError("Expected nonempty int64 audio tokens [T,8]")
    if frames.min() < 0 or frames.max() >= vocab:
        raise ValueError(f"Audio payload outside codec indices [0,{vocab})")
    edges = frames.new_full((1, CODEBOOKS), bos), frames.new_full((1, CODEBOOKS), eos)
    return F.pad(torch.cat((edges[0], frames, edges[1])) + offset, (0, 1))


def pack_batch(examples, cfg):
    """Use the task, independently of text conditioning, to select audio targets."""
    sequences, routes, stages = [], [], []
    for reason, reconstruction, prefix, task in examples:
        if task not in ("reca", "t2a") or (task == "t2a" and prefix is None):
            raise ValueError("Expected ReCA or T2A with its native text prefix")
        reason = _audio_segment(reason, cfg.reason_bos, cfg.reason_eos, 0, REASON_VOCAB)
        reconstruction = _audio_segment(reconstruction, cfg.semantic_bos, cfg.semantic_eos,
                                        cfg.audio_reason_card, RECONSTRUCTION_VOCAB)
        audio = torch.cat((reason, reconstruction))
        route = torch.ones_like(audio, dtype=torch.bool)
        route[:, -1] = False
        stage = torch.cat((audio.new_full((len(reason),), int(task == "t2a")),
                           audio.new_full((len(reconstruction),), 2)))
        if prefix is not None:
            text, mask = prefix
            if (text.ndim != 2 or text.shape[1] != CODEBOOKS + 1 or mask.shape != text.shape or not len(text)
                    or text.dtype != torch.long or mask[:, :-1].any() or not mask[:, -1].all()):
                raise ValueError("Expected a text-only prefix with the native modality mask")
            audio = torch.cat((text, audio))
            route = torch.cat((mask.bool(), route))
            stage = torch.cat((stage.new_zeros(len(text)), stage))
        sequences.append(audio)
        routes.append(route)
        stages.append(stage)
    return tuple(pad_sequence(rows, batch_first=True) for rows in (sequences, routes, stages))


def pack_restoration(source, target, instruction, cfg, *, supervise_reason):
    task = "t2a" if supervise_reason else "reca"
    tokens, route, stage = pack_batch([(*target, instruction, task)], cfg)
    source_reason, source_reconstruction = source
    context = torch.cat((
        _audio_segment(source_reason, cfg.reason_bos, cfg.reason_eos, 0, REASON_VOCAB),
        _audio_segment(source_reconstruction, cfg.semantic_bos, cfg.semantic_eos,
                       cfg.audio_reason_card, RECONSTRUCTION_VOCAB),
    )).unsqueeze(0)
    context_route = torch.ones_like(context, dtype=torch.bool)
    context_route[..., -1] = False
    split = instruction[0].shape[0]
    return (
        torch.cat((tokens[:, :split], context, tokens[:, split:]), dim=1),
        torch.cat((route[:, :split], context_route, route[:, split:]), dim=1),
        torch.cat((stage[:, :split], stage.new_zeros((1, context.shape[1])), stage[:, split:]), dim=1),
    )


def pack_stream_restoration(source, target, instruction, cfg, stream):
    """Replace one source payload, with visibility separate from the native route."""
    if stream not in STAGES:
        raise ValueError("Expected the single source stream to retain")
    omit = 1 - STAGES.index(stream)
    substituted = tuple(torch.zeros_like(value) if i == omit else value
                        for i, value in enumerate(source))
    packed = pack_restoration(substituted, target, instruction, cfg, supervise_reason=True)
    keep = torch.ones_like(packed[2], dtype=torch.bool)
    start = len(instruction[0]) + 1 + (len(source[0]) + 2 if omit else 0)
    keep[:, start:start + len(source[omit])] = False
    return packed, keep


def audio_objective(logits, labels, stages, stage_weights=None):
    """Equal weight per supervised codebook token over the full audio vocabulary."""
    if logits.ndim != 3 or logits.shape[1] != CODEBOOKS or labels.shape != logits.shape[:2]:
        raise ValueError("Expected native audio logits [N,8,V] and labels [N,8]")
    if stages.shape != labels.shape[:1] or ((stages < 0) | (stages > 2)).any():
        raise ValueError("Expected one valid stage ID per audio frame")
    active = stages != 0
    if not active.any():
        raise ValueError("No active audio targets")
    relevant, targets = logits[active].float(), labels[active]
    losses = F.cross_entropy(relevant.flatten(0, 1), targets.flatten(), reduction="none").reshape_as(targets)
    stats = {}
    with torch.no_grad():
        correct = relevant.argmax(dim=-1).eq(targets)
        for idx, name in enumerate(STAGES, 1):
            phase = stages[active] == idx
            stats[f"{name}_count"] = int(phase.sum()) * CODEBOOKS
            stats[f"{name}_nll_sum"] = float(losses[phase].sum())
            stats[f"{name}_correct"] = int(correct[phase].sum())
    if stage_weights is None:
        return losses.mean(), stats
    return (losses * stage_weights[stages[active] - 1, None]).sum(), stats


def boundary_statistics(logits, labels, stages, cfg):
    """First-codebook teacher-forced statistics at target BOS and EOS."""
    reason = torch.where(stages == 1)[0]
    reconstruction = torch.where(stages == 2)[0]
    indices = torch.stack((reason[0], reason[-1], reconstruction[0], reconstruction[-1]))
    ids = labels.new_tensor((cfg.reason_bos, cfg.reason_eos, cfg.semantic_bos + cfg.audio_reason_card,
                             cfg.semantic_eos + cfg.audio_reason_card))
    if not labels[indices].eq(ids[:, None]).all():
        raise ValueError("Target audio stage boundary changed")
    rows = logits[indices, 0].float()
    nll = -rows.log_softmax(dim=-1).gather(1, ids[:, None]).squeeze(1)
    margin = rows.gather(1, ids[:, None]).squeeze(1) - rows[:, ids[-1]]
    return torch.stack((rows.argmax(-1).eq(ids), nll, margin), dim=-1).double()


def model_objective(model, packed, stage_weights=None, *, boundary_cfg=None):
    tokens, route, stage = packed
    loss_mask = route & (stage != 0).unsqueeze(-1)
    labels = tokens[:, 1:, :CODEBOOKS].contiguous()
    selected = route[:, 1:, 0]
    _, logits, native_labels, native_mask = model(tokens[:, :-1].contiguous(), labels, route, loss_mask)
    if not (torch.equal(native_labels, labels[selected]) and torch.equal(native_mask, loss_mask[:, 1:][selected])):
        raise ValueError("Model_stage3 selected different next-frame labels or loss mask")
    stages = stage[:, 1:][selected]
    loss, stats = audio_objective(logits, native_labels, stages, stage_weights)
    if boundary_cfg is not None:
        with torch.no_grad():
            stats["boundaries"] = boundary_statistics(logits, native_labels, stages, boundary_cfg)
    return loss, stats


def save_checkpoint(path, named, optimizer, scaler, protocol, cursor, updates):
    if path.exists():
        raise FileExistsError(path)
    state = dict(version=1, protocol=protocol, cursor=cursor, updates=updates,
                 weights={name: param.detach().cpu() for name, param in named.items()},
                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                 cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = type(path)(temp.name)
    try:
        torch.save(state, pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def restore_checkpoint(path, named, optimizer, scaler, protocol):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["version"] != 1 or state["protocol"] != protocol or state["weights"].keys() != named.keys()
            or len(state["cuda_rng"]) != (torch.cuda.device_count() if torch.cuda.is_initialized() else 0)
            or not 0 <= state["updates"] <= state["cursor"]):
        raise ValueError("Incompatible checkpoint training protocol")
    for key, param in named.items():
        value = state["weights"][key]
        if value.shape != param.shape or value.dtype != param.dtype:
            raise ValueError(f"Incompatible checkpoint parameter {key}")
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    with torch.no_grad():
        for key, param in named.items():
            param.copy_(state["weights"][key])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["cursor"], state["updates"]


def update(model, packed, trainable, optimizer, scaler, use_fp16):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
        loss, stats = model_objective(model, packed)
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite audio loss")
    scaler.scale(loss).backward()
    return dict(stats, loss=float(loss.detach()), **finish_update(trainable, optimizer, scaler))


def finish_update(trainable, optimizer, scaler):
    scale = scaler.get_scale()
    scaler.unscale_(optimizer)
    norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0))
    stepped = False
    if math.isfinite(norm):
        scaler.step(optimizer)
        scaler.update()
        stepped = True
    elif scaler.is_enabled():
        scaler.update(new_scale=scale * scaler.get_backoff_factor())
    else:
        raise RuntimeError("Nonfinite gradient norm in FP32")
    return dict(grad_norm=norm if math.isfinite(norm) else None,
                scale=scale, scale_after=scaler.get_scale(), stepped=stepped)

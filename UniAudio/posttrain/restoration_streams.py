"""Fixed source slots and sharded task-gradient diagnostics for UniAudio."""

from contextlib import contextmanager
import math

import torch
from torch import distributed as dist


GLOBAL_TRANSFORMERS = ("audio_understanding_expert", "backbone", "audio_generation_expert")


def causal_source_mask(keep, dtype):
    if keep.ndim != 2 or keep.dtype != torch.bool or not keep[:, 0].all():
        raise ValueError("Expected a visible first prompt token and one key mask per sequence")
    length = keep.shape[-1]
    causal = torch.ones((length, length), device=keep.device, dtype=torch.bool).tril()
    allowed = causal & keep[:, None, None, :]
    return torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, -torch.inf)


@contextmanager
def mask_source_keys(model, keep, *, cached=False):
    """Inject a batch-local attention mask through the native GPT block API."""
    if keep is None:
        yield
        return
    mask = None if cached else causal_source_mask(keep, torch.float32)

    def apply(_, args):
        if len(args) != 6:
            raise ValueError("Unexpected native GPT block API for source masking")
        if cached:
            native = args[3]
            if native is None or args[4] is None:
                raise ValueError("Expected native KV-cache attention")
            width = native.shape[-1]
            keys = torch.nn.functional.pad(keep[:, :width], (0, max(0, width - keep.shape[-1])), value=True)
            result = native & keys[:, None, None, :] if native.dtype == torch.bool else native.masked_fill(
                ~keys[:, None, None, :], -torch.inf
            )
            return (*args[:3], result, *args[4:])
        if args[3] is not None or args[4] is not None or args[0].shape[:2] != keep.shape:
            raise ValueError("Expected native non-KV GPT block attention for source masking")
        return (*args[:3], mask.clone(), *args[4:])

    handles = []
    try:
        for name in GLOBAL_TRANSFORMERS:
            for block in getattr(model, name).transformer.h:
                handles.append(block.register_forward_pre_hook(apply))
        yield
    finally:
        for handle in handles:
            handle.remove()


def snapshot_task_gradients(train):
    return {name: param.grad.detach().clone()
            for module in train.values() for name, param in module.items() if param.numel() and param.grad is not None}


def task_gradient_metrics(tta_squared, aux_squared, dot, weight):
    tta, weighted = math.sqrt(tta_squared), math.sqrt(aux_squared)
    return dict(tta_norm=tta, restore_norm=weighted / weight, weighted_restore_norm=weighted,
                cosine=max(-1.0, min(1.0, dot / (tta * weighted))) if tta and weighted else None,
                weighted_norm_ratio=weighted / tta if tta else None)


@torch.no_grad()
def sharded_task_gradient_metrics(train, before, scale, weight, device):
    moments = torch.zeros((len(train), 3), device=device, dtype=torch.float64)
    for i, group in enumerate(train.values()):
        for name, param in group.items():
            if not param.numel():
                continue
            if name not in before or param.grad is None or param.grad.dtype != torch.float32:
                raise RuntimeError(f"Missing FP32 task gradient for {name}")
            tta = before.pop(name).mul_(1 / scale)
            aux = param.grad.detach() - tta
            moments[i, 0] += tta.norm().double().square()
            moments[i, 1] += aux.norm().double().square()
            moments[i, 2] += torch.dot(tta.flatten(), aux.flatten()).double()
    dist.all_reduce(moments)
    if not torch.isfinite(moments).all():
        raise RuntimeError("Nonfinite task-gradient statistics")
    overall = moments.sum(dim=0).tolist()
    return dict(overall=task_gradient_metrics(*overall, weight),
                by_module={group: task_gradient_metrics(*values, weight)
                           for group, values in zip(train, moments.tolist(), strict=True)},
                reconstructed_norm=math.sqrt(max(0.0, overall[0] + overall[1] + 2 * overall[2])))

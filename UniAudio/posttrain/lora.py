"""Generation-expert LoRA and the shared post-training update schedule."""

import math
from collections import Counter

import torch
from torch import nn


SEED = 26061206
EXPOSURES = 2048
ACCUMULATE = 4
WARMUP = 26
PEAK_LR = 5e-5
FINAL_LR = 5e-6
TARGETS = ("qkv", "proj")


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        base = self.base(x)
        delta = self.up(self.down(x.float() if not torch.is_autocast_enabled(x.device.type) else x))
        return base + (self.scale * delta).to(base.dtype)


def attach_lora(model):
    model.requires_grad_(False)
    blocks = model.audio_generation_expert.transformer.h
    if len(blocks) != 2:
        raise ValueError("Expected the published two-layer Generation Expert")
    for block in blocks:
        for target in TARGETS:
            layer = getattr(block.attn, target)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"Expected a linear attention projection: {target}")
            setattr(block.attn, target, LoRALinear(layer))
    named = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if sum(param.numel() for param in named.values()) != 229376:
        raise ValueError("Unexpected trainable LoRA parameter count")
    return named


def load_inference_adapter(model, path, arm, base_sha):
    state = torch.load(path, map_location="cpu", weights_only=True)
    protocol = state["protocol"]
    if (state["cursor"] != EXPOSURES or state["updates"] != EXPOSURES // ACCUMULATE
            or protocol["base_sha256"] != base_sha or protocol["arm"] != arm):
        raise ValueError("Adapter does not match the expected completed arm and Base")
    named = attach_lora(model)
    if state["weights"].keys() != named.keys():
        raise ValueError("Unexpected adapter parameter names")
    with torch.no_grad():
        for name, param in named.items():
            value = state["weights"][name]
            if value.shape != param.shape or value.dtype != param.dtype or not torch.isfinite(value).all():
                raise ValueError(f"Invalid adapter tensor {name}")
            param.copy_(value)
    return model.eval().requires_grad_(False)


def task_weights(tasks, counts):
    pools = Counter()
    for task, count in zip(tasks, counts, strict=True):
        if count <= 0:
            raise ValueError("An accumulation slot has no supervised tokens")
        pools[task] += count
    return [count / (len(pools) * pools[task]) for task, count in zip(tasks, counts, strict=True)]


def learning_rate(index):
    steps = EXPOSURES // ACCUMULATE
    if not 0 <= index < steps:
        raise ValueError("Window index outside the frozen exposure budget")
    if index < WARMUP:
        return PEAK_LR * (index+1) / WARMUP
    progress = (index - (WARMUP-1))/(steps-WARMUP)
    return FINAL_LR + 0.5 * (PEAK_LR-FINAL_LR) * (1 + math.cos(math.pi * progress))

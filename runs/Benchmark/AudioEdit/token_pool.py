"""Uniform temporal averaging of valid projected audio payload tokens."""

import torch
from torch.nn.functional import cosine_similarity


def uniform_time_pool(tokens, count):
    """Pool [time, feature] into equal-width contiguous windows."""
    if tokens.ndim != 2 or not tokens.is_floating_point() or not tokens.numel():
        raise ValueError("Expected a nonempty floating-point [time, feature] tensor")
    if count <= 0 or len(tokens) % count:
        raise ValueError("Pool count must divide the number of valid audio tokens")
    if count == len(tokens):
        return tokens
    windows = tokens.reshape(count, len(tokens) // count, tokens.shape[1])
    return windows.mean(dim=1, dtype=torch.float32).to(tokens.dtype)


def pool_diagnostics(before, after):
    source = before.float()
    compressed = after.float()
    expanded = compressed.repeat_interleave(len(source) // len(compressed), dim=0)
    source_energy = source.square().sum()
    if not torch.isfinite(source_energy) or source_energy <= 0 or not torch.isfinite(expanded).all():
        raise ValueError("Invalid audio features for compression statistics")

    def magnitude(x):
        energy = x.square().sum()
        return dict(tokens=len(x), rms=float((energy / x.numel()).sqrt()), l2=float(energy.sqrt()))

    return dict(
        before=magnitude(source),
        after=magnitude(compressed),
        expanded_energy_retention=float(expanded.square().sum() / source_energy),
        relative_reconstruction_l2=float(((source - expanded).square().sum() / source_energy).sqrt()),
        mean_token_cosine=float(cosine_similarity(source, expanded, dim=-1).mean()),
    )

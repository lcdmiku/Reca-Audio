"""Uniform temporal averaging of valid projected audio payload tokens."""

import torch
from torch.nn.functional import cosine_similarity


def group_width(tokens, count):
    if tokens.ndim != 2 or not tokens.is_floating_point() or not tokens.numel():
        raise ValueError("Expected a nonempty floating-point [time, feature] tensor")
    if count <= 0 or len(tokens) % count:
        raise ValueError("Group count must divide the number of valid audio tokens")
    return len(tokens) // count


def uniform_time_pool(tokens, count):
    """Pool [time, feature] into equal-width contiguous windows."""
    width = group_width(tokens, count)
    if width == 1:
        return tokens
    windows = tokens.reshape(count, width, tokens.shape[1])
    return windows.mean(dim=1, dtype=torch.float32).to(tokens.dtype)


def center_time_samples(tokens, count):
    width = group_width(tokens, count)
    return tokens[width // 2::width]


def token_rms(tokens):
    return tokens.float().square().mean(dim=-1).sqrt()


def median_rms_alignment(reference, pooled):
    medians = []
    for values in (reference, pooled):
        if values.ndim != 1 or not values.numel() or not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid token RMS vector")
        median = float(values.float().quantile(.5))
        if median <= 0:
            raise ValueError("Nonpositive token RMS median")
        medians.append(median)
    return medians[0] / medians[1]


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

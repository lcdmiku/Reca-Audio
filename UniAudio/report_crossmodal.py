"""Summarize paired development diagnostics and render layer trends."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from prepare_base_data import SEED, file_sha, jsonl
from run_base_stage import write_json


PAIRS = (("caption", "reason"), ("caption", "reconstruction"), ("reason", "reconstruction"))
CONTRASTS = (
    ("joint", "caption"), ("reason", "caption"), ("caption", "null"), ("reason", "null"),
    ("wrong_caption", "joint"), ("wrong_reason", "joint"), ("shuffle_reason", "joint"),
    ("local_mask", "joint"), ("spread_mask", "joint"), ("local_mask", "spread_mask"),
    ("registered_reason", "reason"),
)


def normalized(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ValueError("Invalid representation norm")
    return vectors / norms


def retrieval(left, right, centered=False):
    if centered:
        left, right = left - left.mean(0), right - right.mean(0)
    similarity = np.clip(normalized(left) @ normalized(right).T, -1, 1)
    matched = similarity.diagonal()
    ranks = []
    directional = {}
    for name, matrix in (("forward", similarity), ("reverse", similarity.T)):
        higher = (matrix > matched[:, None]).sum(axis=1)
        tied = (matrix == matched[:, None]).sum(axis=1)
        rank = 1 + higher + (tied - 1) / 2
        ranks.append(rank)
        directional[name] = dict(recall1=float(np.mean(rank <= 1)), recall5=float(np.mean(rank <= 5)),
                                 mrr=float(np.mean(1 / rank)))
    negative = (similarity.sum(axis=1) - matched) / (len(matched) - 1)
    result = dict(matched=float(matched.mean()), unmatched=float(negative.mean()),
                  margin=float((matched - negative).mean()), **directional)
    return result, matched, negative, ranks


def clustered_interval(values, group_keys):
    groups = {}
    for key, value in zip(group_keys, values, strict=True):
        groups.setdefault(key, []).append(value)
    weights = np.array([len(records) for records in groups.values()])
    sums = np.array([sum(records) for records in groups.values()])
    draws = np.random.default_rng(SEED).integers(0, len(groups), (4000, len(groups)))
    estimates = sums[draws].sum(1) / weights[draws].sum(1)
    return dict(mean=fmean(values), ci95=np.percentile(estimates, (2.5, 97.5)).tolist(),
                samples=len(values), groups=len(groups))


def paired_delta(rows, first, second, field, band):
    values = [fmean(r["conditions"][first][field][band]) - fmean(r["conditions"][second][field][band]) for r in rows]
    return clustered_interval(values, [r["source_group"] for r in rows])


def summarize_conditions(rows):
    bands = {"all": slice(None), "first": slice(0, 1), "early": slice(1, 10), "late": slice(10, None)}
    modes = rows[0]["conditions"]
    summary = {}
    for mode in modes:
        observations = [row["conditions"][mode] for row in rows]
        summary[mode] = {}
        for name, band in bands.items():
            subset = [item for item in observations if item["nll_by_frame"][band]]
            summary[mode][name] = {
                "rows": len(subset),
                **{field: fmean(fmean(item[field][band]) for item in subset)
                   for field in ("nll_by_frame", "full_nll_by_frame", "js_by_frame")},
                "js_reference": subset[0]["js_reference"],
                "cosine": {stage: fmean(fmean(item["cosine_by_frame"][stage][band]) for item in subset)
                           for stage in subset[0]["cosine_by_frame"]},
            }
        if mode == "reason":
            summary[mode]["js_to_joint"] = fmean(fmean(item["js_to_joint_by_frame"]) for item in observations)
        summary[mode]["nll_by_codebook"] = np.mean([item["nll_by_codebook"] for item in observations], axis=0).tolist()
    deltas = {}
    for a, b in CONTRASTS:
        deltas[f"{a}-{b}"] = {label: paired_delta(
            [r for r in rows if r["conditions"][a]["nll_by_frame"][band]], a, b, "nll_by_frame", band
        ) for label, band in bands.items()}
    return dict(means=summary, paired_nll=deltas, localization=localization(rows))


def localization(rows):
    """Test whether a masked reasoning window affects its corresponding target region."""
    observed = {"local_inside": [], "local_outside": [], "local_inside_minus_outside": [],
                "spread_inside_minus_outside": [], "inside_effect_local_minus_spread": []}
    for row in rows:
        nr, nt = row["lengths"]["reason"], row["lengths"]["reconstruction"]
        width = max(1, nr // 4)
        start = (nr - width) // 2
        time = (2 * np.arange(nt) + 1) * nr // (2 * nt)
        inside = (time >= start) & (time < start + width)
        if not inside.any() or inside.all():
            raise ValueError(f"Invalid localization bins for {row['id']}")
        conditions = row["conditions"]
        joint = np.asarray(conditions["joint"]["nll_by_frame"])
        local = np.asarray(conditions["local_mask"]["nll_by_frame"]) - joint
        spread = np.asarray(conditions["spread_mask"]["nll_by_frame"]) - joint
        observed["local_inside"].append(float(local[inside].mean()))
        observed["local_outside"].append(float(local[~inside].mean()))
        observed["local_inside_minus_outside"].append(float(local[inside].mean() - local[~inside].mean()))
        observed["spread_inside_minus_outside"].append(float(spread[inside].mean() - spread[~inside].mean()))
        observed["inside_effect_local_minus_spread"].append(float((local - spread)[inside].mean()))
    groups = [row["source_group"] for row in rows]
    return {name: clustered_interval(values, groups) for name, values in observed.items()}


def checkpoint_deltas(ep2, ep3):
    differences = {}
    for cohort in ("all", "sound", "music"):
        paired = [(a, b) for a, b in zip(ep2, ep3, strict=True) if cohort == "all" or a["domain"] == cohort]
        groups = [a["source_group"] for a, _ in paired]
        effects = {}
        for condition_a, condition_b in CONTRASTS:
            values = []
            for a, b in paired:
                delta2 = fmean(a["conditions"][condition_a]["nll_by_frame"]) - fmean(a["conditions"][condition_b]["nll_by_frame"])
                delta3 = fmean(b["conditions"][condition_a]["nll_by_frame"]) - fmean(b["conditions"][condition_b]["nll_by_frame"])
                values.append(delta3 - delta2)
            effects[f"{condition_a}-{condition_b}"] = clustered_interval(values, groups)
        differences[cohort] = effects
    return differences


def summarize_view(rows, archive, indices, name, sample_stream):
    items = [rows[i] for i in indices]
    representation = {}
    for left, right in PAIRS:
        layers_a = {key.split("/", 1)[1] for key in archive if key.startswith(left + "/")}
        layers_b = {key.split("/", 1)[1] for key in archive if key.startswith(right + "/")}
        pair = f"{left}:{right}"
        representation[pair] = {}
        for layer in sorted(layers_a & layers_b):
            a = archive[f"{left}/{layer}"][indices].astype(np.float32)
            b = archive[f"{right}/{layer}"][indices].astype(np.float32)
            representation[pair][layer] = {}
            for kind in ("raw", "centered"):
                result, matched, negative, ranks = retrieval(a, b, centered=kind == "centered")
                representation[pair][layer][kind] = result
                for i, row in enumerate(items):
                    record = dict(id=row["id"], cohort=name, pair=pair, layer=layer, metric=kind,
                                  matched=float(matched[i]), mean_unmatched=float(negative[i]),
                                  rank_forward=float(ranks[0][i]), rank_reverse=float(ranks[1][i]))
                    sample_stream.write(json.dumps(record, allow_nan=False) + "\n")
    return dict(rows=len(items), representation=representation, conditions=summarize_conditions(items),
                caption_donor_exact=sum(row["lengths"]["caption_tokens"] == row["donors"]["caption_tokens"]["frames"]
                                        for row in items),
                reason_donor_exact=sum(row["lengths"]["reason"] == row["donors"]["reason"]["frames"] for row in items))


def load_checkpoint(directory):
    config = json.loads((directory / "protocol.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    paths = (directory / "samples.jsonl", directory / "representations.npz")
    for path, field in zip(paths, ("samples_sha256", "representations_sha256"), strict=True):
        if file_sha(path) != summary[field]:
            raise ValueError(f"Incomplete or altered result: {path}")
    rows = jsonl(paths[0])
    if config["smoke_per_domain"] or len(rows) != 160 or summary["rows"] != 160 or len({r["id"] for r in rows}) != 160:
        raise ValueError("Expected complete 160-item diagnostic")
    return config, summary, rows, paths[1]


def make_plots(out, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for col, cohort in enumerate(("all", "sound", "music")):
        for checkpoint, report in models.items():
            data = report["cohorts"][cohort]["representation"]
            for modality, line in (("reason", "-"), ("reconstruction", "--")):
                layers = data[f"caption:{modality}"]
                keys = sorted(key for key in layers if key.startswith("backbone_") and key[-2:].isdigit())
                label = f"{checkpoint} {modality}"
                axes[0, col].plot(range(1, len(keys)+1), [layers[k]["centered"]["margin"] for k in keys],
                                  line, label=label)
                axes[1, col].plot(range(1, len(keys)+1), [layers[k]["centered"]["forward"]["recall5"] for k in keys],
                                  line, label=label)
        axes[0, col].set_title(cohort)
        axes[1, col].set_xlabel("Backbone block")
    axes[0, 0].set_ylabel("Centered cosine margin")
    axes[1, 0].set_ylabel("Caption → audio Recall@5")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "layer_alignment.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    labels = [f"{a}-{b}" for a, b in CONTRASTS]
    x = np.arange(len(labels))
    for ax, cohort in zip(axes, ("all", "sound", "music"), strict=True):
        for i, (ckpt, report) in enumerate(models.items()):
            values = report["cohorts"][cohort]["conditions"]["paired_nll"]
            means = np.array([values[k]["all"]["mean"] for k in labels])
            bounds = np.array([values[k]["all"]["ci95"] for k in labels]).T
            ax.errorbar(means, x + i * 0.2 - 0.1,
                        xerr=np.maximum(0, np.array((means - bounds[0], bounds[1] - means))),
                        marker="o", linestyle="none", capsize=2, label=ckpt)
        ax.set_yticks(x, labels)
        ax.axvline(0, color="0.6", linewidth=1)
        ax.set_title(cohort)
        ax.set_xlabel("Paired NLL difference (nats/token)")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(out / "condition_effects.png", dpi=170)
    plt.close(fig)


def run(out, paths):
    models = {}
    inputs = [(name, *load_checkpoint(path)) for name, path in paths.items()]
    signatures = [tuple((row["id"], row["audio_sha256"], row["reason_sha256"], row["reconstruction_sha256"])
                        for row in item[3]) for item in inputs]
    fixed_fields = ("manifest_sha256", "frozen_development_sha256", "codec_sha256", "config_sha256",
                    "script_sha256", "upstream_commit", "seed", "precision", "conditions")
    if signatures[0] != signatures[1] or any(inputs[0][1][key] != inputs[1][1][key] for key in fixed_fields):
        raise ValueError("Checkpoints saw different cases, cached tokens or protocol")
    out.mkdir(parents=True, exist_ok=False)
    for name, config, summary, rows, features in inputs:
        path = out / f"{name}_per_sample_alignment.jsonl"
        with np.load(features) as archive, path.open("x", encoding="utf-8") as samples:
            # Decompress each tensor once. About 100 MiB per checkpoint.
            vectors = {key: archive[key] for key in archive.files}
            cohorts = {cohort: summarize_view(rows, vectors, [
                i for i, row in enumerate(rows) if cohort == "all" or row["domain"] == cohort
            ], cohort, samples) for cohort in ("all", "sound", "music")}
        models[name] = dict(protocol=config, summary=summary, cohorts=cohorts)
    write_json(out / "metrics.json", models)
    write_json(out / "paired_checkpoint_effects.json", checkpoint_deltas(inputs[0][3], inputs[1][3]))
    make_plots(out, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ep2", "ep3", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, {"ep2": args.ep2, "ep3": args.ep3})

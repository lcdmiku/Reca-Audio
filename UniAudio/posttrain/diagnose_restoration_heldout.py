"""Measure restoration NLL and the first target-frame boundary on held-out audio."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from ar_training import CODEBOOKS, audio_objective, pack_restoration
from export_generation import apply_export
from full_generation_smoke import SEED, load_base
from prepare_restoration import write_lowpass
from reca_prompts import native_prompt_bank
from run_base_stage import file_sha, jsonl, key, load_tokens
from smoke import BASE_SHA


def prepare(args):
    args.audio.mkdir()
    torch.set_num_threads(2)
    rows = jsonl(args.manifest)[:20]
    excluded = {r["source_sha256"] for r in jsonl(args.training)}
    if len(rows) != 20 or len({r["audio_sha256"] for r in rows}) != 20:
        raise ValueError("Expected 20 independent development clips")
    with args.out.open("x", encoding="utf-8") as output:
        for position, row in enumerate(rows):
            original = Path(row["audio"])
            digest = file_sha(original)
            if digest != row["audio_sha256"] or digest in excluded:
                raise ValueError(f"Incompatible held-out audio {row['id']}")
            source = args.audio / f"{key(row['id'])}.wav"
            samples = write_lowpass(original, source)
            output.write(json.dumps(dict(id=row["id"], audio=str(source), audio_sha256=file_sha(source),
                                         position=position, target_audio_sha256=digest, target_samples_24k=samples)) + "\n")


def score(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("Expected one V100")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    cfg, model = load_base(args, 0)
    if args.generation:
        receipt = json.loads(args.generation.with_name("receipt.json").read_text())
        if receipt["export_sha256"] != file_sha(args.generation) or apply_export(model, args.generation, BASE_SHA) != 256:
            raise ValueError("Expected a verified terminal export")
    model.half().eval().requires_grad_(False)
    prompts = native_prompt_bank(args.prompt_bank, args.upstream)
    targets = {r["id"]: r for r in jsonl(args.cache / "full.jsonl")}

    with torch.inference_mode(), args.out.open("x", encoding="utf-8") as output:
        for row in jsonl(args.manifest):
            stem = key(row["id"])
            paths = list(args.cache.glob(f"*/tokens/{stem}_reason.pt"))
            if len(paths) != 1 or targets[row["id"]]["audio_sha256"] != row["target_audio_sha256"]:
                raise ValueError(f"Frozen target cache mismatch for {row['id']}")
            source = tuple(x.T.long() for x in load_tokens(torch, args.source_tokens, stem))
            target = tuple(x.T.long() for x in load_tokens(torch, paths[0].parent, stem))
            index, instruction = prompts.sample(row["position"], SEED)
            tokens, route, stages = (x.cuda() for x in pack_restoration(source, target, instruction, cfg, supervise_reason=True))
            labels = tokens[:, 1:, :CODEBOOKS].contiguous()
            positions = route[:, 1:, 0]
            _, logits, native_labels, _ = model(tokens[:, :-1].contiguous(), labels, route, route & (stages != 0).unsqueeze(-1))
            selected = stages[:, 1:][positions]
            _, stats = audio_objective(logits, native_labels, selected)
            first = int(torch.where(selected == 1)[0][0])
            if not native_labels[first].eq(cfg.reason_bos).all():
                raise ValueError("Target Reasoning did not begin with BOS")
            vec = logits[first, 0].float()
            margin = float(vec[cfg.reason_bos] - vec[cfg.semantic_eos + cfg.audio_reason_card])
            output.write(json.dumps(dict(id=row["id"], prompt_index=index, bos_minus_reconstruction_eos=margin, **stats),
                                    allow_nan=False) + "\n")
            output.flush()


def summarize(args):
    arms = ("base", "restore_reconstruction", "restore_both")
    rows = {arm: jsonl(args.results / f"{arm}.jsonl") for arm in arms}
    expected = [(row["id"], row["prompt_index"]) for row in rows["base"]]
    if len(expected) != 20 or any([(r["id"], r["prompt_index"]) for r in values] != expected
                                  for values in rows.values()):
        raise ValueError("Expected the same held-out samples and prompts across arms")
    scores = {}
    for arm, values in rows.items():
        nll = {stage + "_nll": sum(r[stage + "_nll_sum"] for r in values) / sum(r[stage + "_count"] for r in values)
               for stage in ("reason", "reconstruction")}
        margins = [r["bos_minus_reconstruction_eos"] for r in values]
        scores[arm] = dict(**nll, mean_bos_minus_reconstruction_eos=mean(margins),
                           bos_above_reconstruction_eos=sum(value > 0 for value in margins))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(samples=len(expected), arms=scores), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    evaluation = stages.add_parser("score")
    summary = stages.add_parser("summarize")
    for group, names in ((prep, ("audio", "training", "manifest", "out")),
                         (evaluation, ("upstream", "weights", "manifest", "cache", "source-tokens", "prompt-bank", "out")),
                         (summary, ("results", "out"))):
        for name in names:
            group.add_argument("--" + name, type=Path, required=True)
    evaluation.add_argument("--generation", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "score": score, "summarize": summarize}[args.stage](args)

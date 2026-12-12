"""Teacher-forced and native free restoration on the frozen 20-clip holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ar_training import STAGES, model_objective, pack_restoration, pack_stream_restoration
from export_generation import apply_export
from full_generation_inference_smoke import trace_tokens
from full_generation_smoke import SEED, load_base
from reca_prompts import native_prompt_bank
from restoration_streams import mask_source_keys
from run_base_stage import file_sha, jsonl, key, load_tokens, save_tokens, use_seed
from run_editor import generator_class
from smoke import BASE_SHA


CONDITIONS = ("both", *STAGES)


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


@torch.inference_mode()
def evaluate(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("Expected one V100 per held-out arm")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    cfg, model = load_base(args, 0)
    generation_sha = None
    if args.generation:
        receipt = json.loads(args.generation.with_name("receipt.json").read_text())
        generation_sha = file_sha(args.generation)
        if generation_sha != receipt["export_sha256"] or apply_export(model, args.generation, BASE_SHA) != 256:
            raise ValueError("Expected terminal generation export")
    elif file_sha(args.weights / "llm_ep3.checkpoint") != BASE_SHA:
        raise ValueError("Unexpected Base checkpoint")
    model.half().eval().requires_grad_(False)
    bank = native_prompt_bank(args.prompt_bank, args.upstream)
    generator = generator_class(args.upstream)(model, cfg, audio_tokenizer_config=None, audio_model_path=None,
                text_tokenizer_path=str(args.upstream / "tools/tokenizer/Text2ID/llama3_2_tokenizer"), is_cfg=False)
    targets = {r["id"]: r for r in jsonl(args.cache / "full.jsonl")}
    sources = jsonl(args.manifest)
    if len(sources) != len({r["target_audio_sha256"] for r in sources}) or not sources:
        raise ValueError("Expected independent held-out audio")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "protocol.json").write_text(json.dumps(dict(
        seed="frozen per-sample AR seed", cfg=1, topk=50, temperature=0.9, base_sha256=BASE_SHA,
        generation_sha256=generation_sha,
        source_manifest_sha256=file_sha(args.manifest), conditioning=CONDITIONS, prompt=bank.protocol
    ), indent=2) + "\n")
    frames = []
    original_frame = model.generate_frame

    def capture(*pos, **named):
        sampled = original_frame(*pos, **named)
        frames.append(sampled.detach())
        return sampled

    for condition in CONDITIONS:
        out = args.out / condition / "ar"
        (out / "tokens").mkdir(parents=True)
        with (out / "results.jsonl").open("x") as results, (out.parent / "teacher.jsonl").open("x") as teacher:
            for row in sources:
                stem = key(row["id"])
                target_row = targets[row["id"]]
                assets = list(args.cache.glob(f"*/tokens/{stem}_reason.pt"))
                if (len(assets) != 1 or file_sha(Path(row["audio"])) != row["audio_sha256"]
                        or target_row["audio_sha256"] != row["target_audio_sha256"]):
                    raise ValueError(f"Held-out source/target path changed for {stem}")
                source = tuple(x.T.long() for x in load_tokens(torch, args.source_tokens, stem))
                target = tuple(x.T.long() for x in load_tokens(torch, assets[0].parent, stem))
                prompt_index, prompt = bank.sample(row["position"], SEED)
                if condition == "both":
                    packed = pack_restoration(source, target, prompt, cfg, supervise_reason=True)
                    keep = None
                    payload = source
                else:
                    packed, keep = pack_stream_restoration(source, target, prompt, cfg, condition)
                    payload = tuple(value if STAGES[i] == condition else torch.zeros_like(value)
                                    for i, value in enumerate(source))
                prefix_length = len(prompt[0]) + sum(len(stream) + 2 for stream in source)
                task_text = prompt[0][:, -1]
                fields = dict(reason_seq_1=payload[0].T, semantic_seq_1=payload[1].T)
                keys, types = tuple(fields), ("audio", "audio")
                prefix, route = generator.get_condition_seq(fields, keys, types, task_text)
                if not (torch.equal(prefix, packed[0][0, :prefix_length]) and
                        torch.equal(route.bool(), packed[1][0, :prefix_length])):
                    raise ValueError(f"Native free restoration context differs from training for {stem}")
                with mask_source_keys(model, keep[:, :-1].cuda() if keep is not None else None):
                    _, stats = model_objective(model, tuple(t.cuda() for t in packed), boundary_cfg=cfg)
                stats["boundaries"] = stats["boundaries"].tolist()
                write_row(teacher, dict(id=row["id"], prompt_index=prompt_index, **stats))
                frames.clear()
                generator.mmae_frame_budget = (row["target_samples_24k"] + 1919) // 1920
                seed = use_seed(torch, row["id"])
                digest = hashlib.sha256(prefix.numpy().tobytes() + route.numpy().tobytes()).hexdigest()
                entry = dict(id=row["id"], prompt_index=prompt_index, seed=seed, prefix_sha256=digest,
                             reconstruction_frame_cap=generator.mmae_frame_budget)
                model.generate_frame = capture
                try:
                    keep_prefix = keep[:, :prefix_length].cuda() if keep is not None else None
                    with mask_source_keys(model, keep_prefix, cached=True):
                        audio = generator.generate_audio(task_text, task_name="speech_edit", d=fields, keys=keys,
                                                         types=types, temperature=.9, topk=50, cfg_scale=1.0)
                    entry.update(status="ok", token_frames=save_tokens(torch, out / "tokens", stem, audio))
                except (RuntimeError, ValueError, IndexError) as exc:
                    entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                finally:
                    model.generate_frame = original_frame
                write_row(results, dict(entry, **trace_tokens(frames, cfg)))
                print(condition, row["id"], entry["status"], entry.get("error", ""), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key_name in ("upstream", "weights", "manifest", "cache", "source-tokens", "prompt-bank", "out"):
        parser.add_argument(f"--{key_name}", type=Path, required=True)
    parser.add_argument("--generation", type=Path, help="Optional generation export applied to the original ep3 weights")
    evaluate(parser.parse_args())

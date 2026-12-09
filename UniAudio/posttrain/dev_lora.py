"""Evaluate frozen Base or a scoped LoRA on the text-only generation path."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from ar_training import model_objective, pack_batch
from lora import TARGETS
from train_lora import BASE_SHA, read_jsonl, setup, sha


def load_eval_model(args):
    model, named, cfg, device, tokenizer, packer, prompt = setup(args)
    if args.arm == "base":
        if args.adapter is not None:
            raise ValueError("Base cannot receive an adapter")
        for block in model.audio_generation_expert.transformer.h:
            for target in TARGETS:
                setattr(block.attn, target, getattr(block.attn, target).base)
    else:
        state = torch.load(args.adapter, map_location="cpu", weights_only=True)
        protocol = state["protocol"]
        if (state["cursor"] != 2048 or state["updates"] != 512 or protocol["base_sha256"] != BASE_SHA
                or protocol["arm"] != args.arm or state["weights"].keys() != named.keys()):
            raise ValueError("Unexpected completed training adapter")
        with torch.no_grad():
            for name, value in named.items():
                value.copy_(state["weights"][name])
    return model.eval().requires_grad_(False), cfg, device, tokenizer, packer, prompt


def trace_tokens(sampled, cfg):
    if not sampled:
        return dict(reasoning_eos=False, reconstruction_eos=False, reason_bos=False, reconstruction_bos=False,
                    sampled_frames=0)
    audio = torch.cat(sampled, dim=0).cpu()[:,1:]
    reason_end = torch.where((audio==cfg.reason_eos).all(dim=1))[0]
    recon_end = torch.where((audio==cfg.semantic_eos+cfg.audio_reason_card).all(dim=1))[0]
    switch = int(reason_end[0])+1 if len(reason_end) else len(audio)
    return dict(sampled_frames=len(audio), reasoning_eos=bool(len(reason_end)), reconstruction_eos=bool(len(recon_end)),
                reason_bos=bool((audio[0]==cfg.reason_bos).all()), reconstruction_bos=bool(switch<len(audio) and
                (audio[switch]==cfg.semantic_bos+cfg.audio_reason_card).all()))


def generate(args, rows, model, cfg, tokenizer, prompt):
    import multi_task_inference as native
    from run_base_stage import key, load_generator, save_tokens, use_seed

    cls = load_generator(native, "TTA", ar_only_imports=True)
    generator = cls(model, cfg, audio_tokenizer_config=None, audio_model_path=None,
                    text_tokenizer_path=str(args.upstream/"tools/tokenizer/Text2ID/llama3_2_tokenizer"), is_cfg=False)
    step = model.generate_frame
    recorded = []

    def capture(*position, **kwargs):
        frame = step(*position, **kwargs)
        recorded.append(frame.detach())
        return frame

    model.generate_frame = capture
    tokens = args.out/"tokens"
    tokens.mkdir()
    for row in rows:
        recorded.clear()
        seed = use_seed(torch, row["id"])
        caption = torch.tensor(tokenizer.tokenize(row["caption"]), dtype=torch.long)
        prefix, mask = generator.prepare_AudioGen_task(prompt, caption)
        result = dict(id=row["id"], seed=seed, prefix_sha256=hashlib.sha256(prefix.numpy().tobytes()+mask.numpy().tobytes()).hexdigest())
        try:
            reason, recon = generator.generate_audio(prompt, task_name="TTA", text_token=caption,
                                                      temperature=0.9, topk=50, cfg_scale=1.0)
            result.update(reason_frames=reason.shape[-1], reconstruction_frames=recon.shape[-1],
                          reason_invalid=int(((reason<0)|(reason>=4096)).sum()),
                          reconstruction_invalid=int(((recon<0)|(recon>=8192)).sum()))
            if result["reconstruction_invalid"]:
                raise ValueError("Reconstruction payload includes a reserved or out-of-range Codec token")
            result.update(status="ok", token_frames=save_tokens(torch,tokens,key(row["id"]),(reason,recon)),
                          reason_sha256=hashlib.sha256(reason.cpu().contiguous().numpy().tobytes()).hexdigest(),
                          reconstruction_sha256=hashlib.sha256(recon.cpu().contiguous().numpy().tobytes()).hexdigest())
        except (RuntimeError, ValueError, IndexError) as exc:
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        yield dict(result, **trace_tokens(recorded,cfg))


def teacher(args, rows, model, cfg, device, tokenizer, packer, prompt):
    from run_base_stage import key, load_tokens

    for row in rows:
        stem = key(row["id"])
        directories = list(args.codec_cache.glob(f"*/tokens/{stem}_reason.pt"))
        if len(directories) != 1:
            raise ValueError(f"Missing or duplicate independent dev cache for {row['id']}")
        reason, recon = load_tokens(torch,directories[0].parent,stem)
        caption = torch.tensor(tokenizer.tokenize(row["caption"]), dtype=torch.long)
        prefix = packer.prepare_AudioGen_task(prompt,caption)
        output = dict(id=row["id"])
        for task, condition in (("t2a",prefix),("reca",None)):
            packed = tuple(part.to(device) for part in pack_batch([(reason.T.long(),recon.T.long(),condition,task)],cfg))
            _, stats = model_objective(model,packed)
            output[task] = stats
        yield output


def run(args):
    rows = read_jsonl(args.manifest)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected unique dev IDs")
    if args.mode == "generate" and any(set(row) != {"id","caption"} for row in rows):
        raise ValueError("Text generation requires an isolated id/caption manifest")
    if args.mode == "teacher" and args.codec_cache is None:
        raise ValueError("Teacher-forced diagnostics require the independent development Codec cache")
    if args.mode == "generate" and args.codec_cache is not None:
        raise ValueError("Generation cannot receive a Codec cache")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    args.out.mkdir(parents=True, exist_ok=False)
    model, cfg, device, tokenizer, packer, prompt = load_eval_model(args)
    protocol = dict(arm=args.arm, mode=args.mode, manifest_sha256=sha(args.manifest), base_sha256=BASE_SHA,
                    adapter_sha256=sha(args.adapter) if args.adapter else None, temperature=0.9, topk=50, cfg=1.0,
                    target_seconds=10, model_dtype="fp16", adapter_dtype="fp32_unmerged")
    (args.out/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    with torch.inference_mode(), (args.out/"results.jsonl").open("x",encoding="utf-8") as stream:
        records = (generate(args,rows,model,cfg,tokenizer,prompt) if args.mode == "generate" else
                   teacher(args,rows,model,cfg,device,tokenizer,packer,prompt))
        for row in records:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            stream.flush()
            print(row["id"], row.get("status","ok"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("upstream","weights","manifest","out"):
        p.add_argument(f"--{item}", type=lambda path: Path(path).resolve(), required=True)
    p.add_argument("--arm", choices=("base","reca","t2a","mix"), required=True)
    p.add_argument("--mode", choices=("generate","teacher"), required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--codec-cache", type=Path)
    args = p.parse_args()
    if (args.arm != "base") != (args.adapter is not None):
        p.error("Only adapted arms require --adapter")
    run(args)

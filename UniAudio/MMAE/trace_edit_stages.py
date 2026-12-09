"""Diagnose the native edit boundary tokens on the fixed three-sample smoke."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from lora import TARGETS, load_inference_adapter
from lora_transfer import ARMS
from run_editor import PROMPT, generate, generator_class
from run_base_stage import jsonl, key, load_tokens, published_metadata_types, use_seed


def run(args):
    sys.path.insert(0, str(args.upstream))
    import multi_task_inference as native

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    task = SimpleNamespace(llm_train_config=str(args.weights/"llm_config.yaml"), rank=0,
                           resume=str(args.weights/"llm_ep3.checkpoint"), exp_dir=None, seed=260204683)
    base_sha = next(row.split()[0] for row in (args.weights/"sha256.log").read_text().splitlines()
                    if row.endswith("llm_ep3.checkpoint"))
    cls = generator_class(args.upstream)
    with torch.serialization.safe_globals(published_metadata_types()):
        cfg, model, _ = native._load_config_and_llm(task)
    model.half().eval().requires_grad_(False)
    step, frames = model.generate_frame, []

    def capture(*positional, **named):
        sampled = step(*positional, **named)
        frames.append(sampled.detach())
        return sampled

    model.generate_frame = capture
    with args.out.open("x", encoding="utf-8") as stream:
        for arm in ("base", *ARMS):
            if arm != "base":
                load_inference_adapter(model, args.adapters/arm/"after2048.pt", arm, base_sha)
            generator = cls(model,cfg,audio_tokenizer_config=None,audio_model_path=None,
                            text_tokenizer_path=str(args.upstream/"tools/tokenizer/Text2ID/llama3_2_tokenizer"),is_cfg=False)
            prompt = torch.tensor(generator._text_tokenizer.tokenize(PROMPT),dtype=torch.long)
            for row in jsonl(args.manifest):
                frames.clear()
                seed = use_seed(torch,row["id"])
                source = load_tokens(torch,args.source,key(row["id"]))
                error = None
                try:
                    generate(generator,prompt,row,source)
                except (RuntimeError, ValueError, IndexError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                codes = torch.cat(frames,dim=0).cpu()[:,1:] if frames else torch.empty(0,8)
                ended = torch.where((codes==cfg.reason_eos).all(dim=1))[0]
                record = dict(arm=arm,id=row["id"],seed=seed,error=error,generated_frames=len(codes),
                              reason_eos_frame=int(ended[0])+1 if len(ended) else None,
                              reconstruction_eos=bool((codes==cfg.semantic_eos+cfg.audio_reason_card).all(dim=1).any()))
                stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                stream.flush()
            if arm != "base":
                for block in model.audio_generation_expert.transformer.h:
                    for target in TARGETS:
                        setattr(block.attn,target,getattr(block.attn,target).base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("upstream","weights","adapters","manifest","source","out"):
        p.add_argument("--"+field,type=Path,required=True)
    run(p.parse_args())

"""Load a generation-only export into Model_stage3 and trace native inference."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import torch

from dev_lora import generate as generate_tta, trace_tokens
from export_generation import apply_export
from run_base_stage import file_sha, jsonl, key, load_tokens, published_metadata_types, save_tokens, use_seed


def generate_edit(args, rows, model, cfg):
    from prepare_smoke import validate_editor
    from run_editor import PROMPT, generate, generator_class

    generator = generator_class(args.upstream)(model,cfg,audio_tokenizer_config=None,audio_model_path=None,
                      text_tokenizer_path=str(args.upstream/"tools/tokenizer/Text2ID/llama3_2_tokenizer"),is_cfg=False)
    prompt = torch.tensor(generator._text_tokenizer.tokenize(PROMPT),dtype=torch.long)
    recorded = []
    step = model.generate_frame

    def capture(*pos,**named):
        sampled = step(*pos,**named)
        recorded.append(sampled.detach())
        return sampled

    model.generate_frame = capture
    out = args.out/"tokens"
    out.mkdir()
    for row in rows:
        validate_editor(row)
        recorded.clear()
        stem = key(row["id"])
        entry = dict(id=row["id"],seed=use_seed(torch,row["id"]))
        try:
            pair, trace = generate(generator,prompt,row,load_tokens(torch,args.source_tokens,stem))
            entry.update(trace)
            reason, recon = pair
            entry.update(reason_invalid=int(((reason<0)|(reason>=4096)).sum()),
                         reconstruction_invalid=int(((recon<0)|(recon>=8192)).sum()))
            if entry["reconstruction_invalid"]:
                raise ValueError("Generated reconstruction contains reserved Codec indices")
            entry.update(status="ok",token_frames=save_tokens(torch,out,stem,pair),
                         reason_sha256=hashlib.sha256(reason.cpu().contiguous().numpy().tobytes()).hexdigest(),
                         reconstruction_sha256=hashlib.sha256(recon.cpu().contiguous().numpy().tobytes()).hexdigest())
        except (RuntimeError, ValueError, IndexError) as exc:
            entry.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        yield dict(entry,**trace_tokens(recorded,cfg))


def run(args):
    rows = jsonl(args.manifest)
    if not rows or len({key(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Expected unique, nonempty sample IDs")
    if args.task=="tta" and any(set(r)!={"id","caption"} for r in rows):
        raise ValueError("T2A only accepts text-only manifests")
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(7,0):
        raise ValueError("Expose one V100 to this inference smoke")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != "dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c":
        raise ValueError(f"Unexpected UniAudio revision {revision}")
    sys.path.insert(0,str(args.upstream))
    import multi_task_inference as native
    from tools.tokenizer.Text2ID.text_tokenizer import TextTokenizer

    model_name = "llm_ep3.checkpoint"
    base_sha = next(line.split()[0] for line in (args.weights/"sha256.log").read_text().splitlines()
                    if line.endswith(model_name))
    settings = SimpleNamespace(llm_train_config=str(args.weights/"llm_config.yaml"),rank=0,
                              resume=str(args.weights/model_name),exp_dir=None,seed=260204683)
    start = time.perf_counter()
    with torch.serialization.safe_globals(published_metadata_types()):
        cfg, model, _ = native._load_config_and_llm(settings)
    update = apply_export(model,args.generation,base_sha) if args.generation else 0
    model.half().eval().requires_grad_(False)
    args.out.mkdir(parents=True,exist_ok=False)
    if args.task=="tta":
        tokenizer = TextTokenizer(checkpoint_dir=str(args.upstream/"tools/tokenizer/Text2ID/llama3_2_tokenizer"))
        prompt = native._get_prompt_tensor(SimpleNamespace(prompt_text="text-to-audio generation",prompt_json=None),tokenizer,"TTA")
        generate = generate_tta(args,rows,model,cfg,tokenizer,prompt)
    else:
        generate = generate_edit(args,rows,model,cfg)
    load_seconds = time.perf_counter() - start
    (args.out/"protocol.json").write_text(json.dumps(dict(task=args.task,update=update,base_sha256=base_sha,
        upstream=revision, temperature=0.9, topk=50, cfg=1.0,
        source_tokens=str(args.source_tokens) if args.source_tokens else None,
        generation_sha256=file_sha(args.generation) if args.generation else None,
        manifest_sha256=file_sha(args.manifest),dtype="float16"),indent=2)+"\n",encoding="utf-8")
    with torch.inference_mode(), (args.out/"results.jsonl").open("x",encoding="utf-8") as file:
        for item in generate:
            file.write(json.dumps(item,allow_nan=False)+"\n")
            file.flush()
            print(item["id"],item["status"],item.get("error",""),flush=True)
    (args.out/"summary.json").write_text(json.dumps(dict(
        rows=len(rows), load_seconds=load_seconds, total_seconds=time.perf_counter()-start,
        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved()
    ),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("upstream","weights","manifest","out"):
        p.add_argument("--"+flag,type=lambda path:Path(path).resolve(),required=True)
    p.add_argument("--task",choices=("tta","edit"),required=True)
    p.add_argument("--generation",type=Path)
    p.add_argument("--source-tokens",type=Path)
    args = p.parse_args()
    if (args.task=="edit") != bool(args.source_tokens):
        p.error("Only the Edit probe can receive source audio tokens")
    run(args)

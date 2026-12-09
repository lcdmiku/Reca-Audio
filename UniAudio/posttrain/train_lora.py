"""Train published UniAudio ep3 with scoped LoRA and a frozen AudioCaps cache."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import torch

from ar_training import finish_update, model_objective, pack_batch, restore_checkpoint, save_checkpoint
from lora import ACCUMULATE, EXPOSURES, SEED, attach_lora, learning_rate, task_weights
from reca_prompts import native_prompt_bank
from smoke import BASE_SHA, REVISION


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def setup(args):
    sys.path.insert(0, str(args.upstream))
    import multi_task_inference as native
    from run_base_stage import load_generator, published_metadata_types
    from tools.tokenizer.Text2ID.text_tokenizer import TextTokenizer

    flags = SimpleNamespace(llm_train_config=str(args.weights/"llm_config.yaml"), rank=0,
                            resume=str(args.weights/"llm_ep3.checkpoint"), exp_dir=None, seed=SEED)
    with torch.serialization.safe_globals(published_metadata_types()):
        cfg, model, device = native._load_config_and_llm(flags)
    model.half().eval()
    torch.manual_seed(SEED)
    named = attach_lora(model)
    tokenizer = TextTokenizer(checkpoint_dir=str(args.upstream/"tools/tokenizer/Text2ID/llama3_2_tokenizer"))
    cls = load_generator(native, "TTA", ar_only_imports=True)
    packer = cls.__new__(cls)
    packer.parallel_number, packer.empty_token = cfg.parallel_number, 0
    packer.special_token_dict = packer.get_special_token()
    prompt = native._get_prompt_tensor(SimpleNamespace(prompt_text="text-to-audio generation", prompt_json=None),
                                       tokenizer, "TTA")
    return model, named, cfg, device, tokenizer, packer, prompt


def task_for(arm, index):
    return ("reca", "t2a")[index % 2] if arm == "mix" else arm


def validate_inputs(args):
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    weights = dict((name, digest) for digest, name in (line.split("  ", 1) for line in (args.weights/"sha256.log").read_text().splitlines()))
    if revision != REVISION or weights.get("llm_ep3.checkpoint") != BASE_SHA or "ReasoningCodec.checkpoint" not in weights:
        raise ValueError("Unexpected Base or Codec receipt")
    rows, order = read_jsonl(args.manifest), read_jsonl(args.order)
    if (len(order) != EXPOSURES or len(rows) != args.limit or
            args.limit not in (64, 128, EXPOSURES) or not 0 < args.end <= args.limit or args.end % ACCUMULATE):
        raise ValueError("Inconsistent train cohort or incomplete accumulation window")
    hashes = hashlib.sha256()
    for index, (row, expected) in enumerate(zip(rows, order[:args.limit], strict=True)):
        if (row["position"] != index or row["id"] != expected["id"] or row["caption"] != expected["caption"] or
                row["source_sha256"] != expected["sha256"] or row["youtube_id"] != expected["youtube_id"]):
            raise ValueError(f"Training cache order differs at {index}")
        for suffix in ("reason", "semantic"):
            name = f"{row['id']}_{suffix}.pt"
            hashes.update(sha(args.tokens/name).encode("ascii"))
    protocol = dict(arm=args.arm, seed=SEED, upstream=revision, base_sha256=BASE_SHA, codec_sha256=weights["ReasoningCodec.checkpoint"],
                    config_sha256=sha(args.weights/"llm_config.yaml"), order_sha256=sha(args.order),
                    manifest_sha256=sha(args.manifest), token_tree_sha256=hashes.hexdigest(),
                    train_budget=EXPOSURES, gradient_accumulation=ACCUMULATE, precision="fp16_autocast_fp32_lora_ce",
                    adapter=dict(scope="audio_generation_expert.attn.{qkv,proj}", rank=8, alpha=16, dropout=0),
                    max_lr=5e-5, final_lr=5e-6, warmup_windows=26, optimizer="AdamW", betas=[.9,.999],
                    weight_decay=0, clip_norm=1.0, codebook_weighting="equal", data_limit=args.limit)
    return rows, protocol


def prepare(row, task, args, cfg, device, tokenizer, packer, prompt, reca_prompts):
    from run_base_stage import load_tokens

    reason, recon = load_tokens(torch, args.tokens, row["id"])
    prompt_index, prefix = None, None
    if task == "t2a":
        caption = torch.tensor(tokenizer.tokenize(row["caption"]), dtype=torch.long)
        prefix = packer.prepare_AudioGen_task(prompt, caption)
    elif reca_prompts:
        prompt_index, prefix = reca_prompts.sample(row["position"], SEED)
    packed = pack_batch([(reason.T.long(), recon.T.long(), prefix, task)], cfg)
    counts = ((packed[2][:,1:] == 1).sum().item()*8, (packed[2][:,1:] == 2).sum().item()*8)
    return tuple(t.to(device) for t in packed), counts, prompt_index


def run_window(model, named, batches, tasks, ids, optimizer, scaler, index):
    rate = learning_rate(index)
    for group in optimizer.param_groups:
        group["lr"] = rate
    coefficients = task_weights(tasks, [sum(counts) for _, counts, _ in batches])
    optimizer.zero_grad(set_to_none=True)
    records = []
    for batch, task, key, coefficient in zip(batches, tasks, ids, coefficients, strict=True):
        packed, counts, prompt_index = batch
        with torch.autocast("cuda", dtype=torch.float16):
            loss, stats = model_objective(model, packed)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss for {key}")
        if (stats["reason_count"],stats["reconstruction_count"]) != counts:
            raise ValueError(f"Misaligned supervision for {key}")
        scaler.scale(loss*coefficient).backward()
        record = dict(stats, id=key, task=task, loss=float(loss.detach()), coefficient=coefficient)
        if prompt_index is not None:
            record["reca_prompt_index"] = prompt_index
        records.append(record)
    if any(param.grad is None for param in named.values()):
        raise RuntimeError("An attached adapter did not participate in backward")
    return dict(lr=rate, samples=records, **finish_update(list(named.values()), optimizer, scaler))


def train(args):
    rows, protocol = validate_inputs(args)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("Expose one V100 to each training arm")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    model, named, cfg, device, tokenizer, packer, prompt = setup(args)
    reca_prompts = None
    if args.reca_prompt_bank and args.arm != "t2a":
        reca_prompts = native_prompt_bank(args.reca_prompt_bank, args.upstream, tokenizer)
        protocol["reca_prompt_bank"] = reca_prompts.protocol
    preprocess = cfg, device, tokenizer, packer, prompt, reca_prompts
    (args.out/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    load_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    frozen = [(p,p._version) for p in model.parameters() if not p.requires_grad]
    optimizer = torch.optim.AdamW(named.values(), lr=learning_rate(0), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    cursor, updates = restore_checkpoint(args.resume, named, optimizer, scaler, protocol) if args.resume else (0, 0)
    if cursor % ACCUMULATE or not cursor < args.end:
        raise ValueError("Resume cursor does not precede the requested endpoint")
    make_update = lambda offset: make_window(args, model, named, optimizer, scaler, rows, offset, preprocess)
    smoke = args.limit < EXPOSURES
    replay_offset = args.limit - ACCUMULATE
    smoke_resume = args.out/f"after{replay_offset:04}.pt"
    counts = Counter()
    with (args.out/"windows.jsonl").open("x", encoding="utf-8") as file:
        for offset in range(cursor, args.end, ACCUMULATE):
            if smoke and offset == replay_offset:
                save_checkpoint(smoke_resume, named, optimizer, scaler, protocol, offset, updates)
            record = make_update(offset)
            updates += int(record["stepped"])
            counts.update(row["task"] for row in record["samples"])
            exposure = offset + ACCUMULATE
            file.write(json.dumps(dict(record, exposure=exposure, updates=updates), allow_nan=False)+"\n")
            file.flush()
            if exposure in {512,1024,2048,args.end}:
                save_checkpoint(args.out/f"after{exposure:04}.pt", named, optimizer, scaler, protocol, exposure, updates)
    replay = None
    if smoke:
        endpoint = {name: p.detach().clone() for name,p in named.items()}
        cursor0, updates0 = restore_checkpoint(smoke_resume, named, optimizer, scaler, protocol)
        replay = make_update(cursor0)==record and updates0+1==updates and all(torch.equal(p, endpoint[name]) for name,p in named.items())
        if not replay or updates != args.limit // ACCUMULATE:
            raise RuntimeError("Real-data smoke failed exact checkpoint replay or skipped an update")
    if any(p.grad is not None or p._version != version for p,version in frozen):
        raise RuntimeError("Frozen weights changed")
    torch.cuda.synchronize()
    result = dict(arm=args.arm, exposure=args.end, successful_updates=updates, updates_expected=args.end//ACCUMULATE,
                  trainable_parameters=sum(p.numel() for p in named.values()), task_counts=counts, resume_replay_exact=replay,
                  peak_load_allocated=load_peak, peak_train_allocated=torch.cuda.max_memory_allocated(),
                  peak_train_reserved=torch.cuda.max_memory_reserved(), load_seconds=loaded-start,
                  train_seconds=time.perf_counter()-loaded, gpu=torch.cuda.get_device_name())
    (args.out/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def make_window(args, model, named, optimizer, scaler, rows, offset, preprocess):
    tasks = [task_for(args.arm, index) for index in range(offset, offset+ACCUMULATE)]
    window = rows[offset:offset+ACCUMULATE]
    batches = [prepare(row, task, args, *preprocess) for row, task in zip(window, tasks, strict=True)]
    return run_window(model, named, batches, tasks, [row["id"] for row in window], optimizer, scaler, offset//ACCUMULATE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "weights", "order", "manifest", "tokens", "out"):
        p.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    p.add_argument("--arm", choices=("reca","t2a","mix"), required=True)
    p.add_argument("--limit", type=int, default=EXPOSURES)
    p.add_argument("--end", type=int)
    p.add_argument("--resume", type=Path)
    p.add_argument("--reca-prompt-bank", type=Path)
    args = p.parse_args()
    args.end = args.limit if args.end is None else args.end
    if args.limit < EXPOSURES and args.end != args.limit:
        p.error("Use the full short-cohort endpoint for engineering smoke")
    train(args)

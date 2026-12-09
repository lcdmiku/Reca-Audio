"""Run two real AudioCaps ReCA updates with sharded full generation parameters."""

import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from ar_training import model_objective, pack_batch, restore_checkpoint, save_checkpoint
from fsdp_checkpoint import checked_shard, file_digest
from full_generation import configure_scope, optimizer_groups
from reca_prompts import native_prompt_bank
from run_base_stage import file_sha, jsonl, load_tokens, published_metadata_types
from smoke import BASE_SHA, REVISION


FROZEN_MODULES = ("audio_embeddings", "audio_understanding_expert", "backbone")
LR = 2e-5
SEED = 26061207


def frozen_group(name):
    if name.startswith("backbone.transformer.wte."):
        return "text_embedding"
    if name.startswith("backbone."):
        return "backbone_excluding_text_embedding"
    return name.partition(".")[0]


def digest_parameters(parameters):
    hashes = {}
    with torch.no_grad():
        for name, param in parameters.items():
            group = frozen_group(name)
            digest = hashes.setdefault(group, hashlib.sha256())
            digest.update(name.encode()+b"\0")
            if param.numel():
                digest.update(memoryview(param.detach().cpu().contiguous().numpy()).cast("B"))
    return {group: value.hexdigest() for group,value in hashes.items()}


def load_base(args, local_rank):
    sys.path.insert(0, str(args.upstream))
    import multi_task_inference as native

    config = args.weights/"llm_config.yaml"
    weights = args.weights/"llm_ep3.checkpoint"
    flags = SimpleNamespace(llm_train_config=str(config), rank=local_rank, resume=str(weights), exp_dir=None,
                            seed=SEED)

    # Native construction and strict load, with shared file-backed pages across ranks.
    def mapped_restore(resume, exp_dir, model, device):
        payload = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)["model"]
        payload = {name.removeprefix("module."): value for name, value in payload.items()}
        model.load_state_dict(payload, strict=True)

    restore = native.resume_for_inference
    native.resume_for_inference = mapped_restore
    try:
        with torch.serialization.safe_globals(published_metadata_types()):
            cfg, model, _ = native._load_config_and_llm(flags)
    finally:
        native.resume_for_inference = restore
    return cfg, model.eval()


def prepare_inputs(args, cfg, rank, world, device, prompts):
    rows = jsonl(args.manifest)
    cohort = rows[:args.updates * world]
    if (len(cohort) != args.updates * world or len({row["id"] for row in cohort}) != len(cohort)
            or any(row["position"] != i or row["seconds"] > 10 for i,row in enumerate(cohort))):
        raise ValueError("Expected the frozen real AudioCaps training prefix")
    batches = []
    for row in cohort[rank::world]:
        reason, recon = load_tokens(torch,args.tokens,row["id"])
        prompt_index, prefix = prompts.sample(row["position"], SEED) if prompts else (None, None)
        packed = pack_batch([(reason.T.long(), recon.T.long(), prefix, "reca")],cfg)
        count = int((packed[2][:,1:]==2).sum())*8
        batches.append((row["id"],tuple(value.to(device) for value in packed),count,prompt_index))
    return batches, [row["id"] for row in cohort]


def checkpoint(root, rank, named, opt, scaler, protocol, update):
    if rank == 0:
        root.mkdir(exist_ok=False)
    dist.barrier()
    shard = root/f"rank{rank:02d}.pt"
    batch_size = protocol.get("effective_batch", protocol["world_size"])
    save_checkpoint(shard,named,opt,scaler,dict(protocol,rank=rank),update*batch_size,update)
    digests = [None]*protocol["world_size"]
    dist.all_gather_object(digests,file_digest(shard))
    if rank == 0:
        pending = root/"pending.json"
        pending.write_text(json.dumps(dict(protocol=protocol,update=update,digests=digests),indent=2)+"\n",encoding="utf-8")
        pending.rename(root/"COMMITTED.json")
    dist.barrier()


def audit_writable(train, snapshots, device):
    record = {}
    with torch.no_grad():
        for module, group in train.items():
            totals = torch.zeros(4, device=device, dtype=torch.float64)
            for name, param in group.items():
                if not param.numel():
                    continue
                if param.grad is None or param.grad.dtype != torch.float32:
                    raise RuntimeError(f"Missing FP32 gradient for local shard of {name}")
                grad = param.grad.detach()
                change = param.detach()-snapshots[name].to(device)
                totals[0] += torch.linalg.vector_norm(grad).double().square()
                totals[1] += torch.linalg.vector_norm(change).double().square()
                totals[2] += torch.count_nonzero(grad)
                totals[3] += torch.count_nonzero(change)
            dist.all_reduce(totals)
            grad_sq, change_sq, grads, changed = totals.tolist()
            if not (math.isfinite(grad_sq) and math.isfinite(change_sq) and grad_sq>0 and change_sq>0):
                raise RuntimeError(f"No finite measured gradient/update for {module}")
            record[module] = dict(grad_l2_after_clip=math.sqrt(grad_sq),delta_l2=math.sqrt(change_sq),
                                  nonzero_gradient_entries=int(grads),changed_entries=int(changed))
    return record


def run(args):
    started = time.perf_counter()
    rank, world, local_rank = (int(os.environ[key]) for key in ("RANK","WORLD_SIZE","LOCAL_RANK"))
    if world != 8 or torch.cuda.device_count() != 8:
        raise ValueError("This smoke requires eight visible V100 devices and eight local ranks")
    device = torch.device("cuda",local_rank)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (7,0):
        raise ValueError("Expected a V100")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=8))
    if args.checkpoint or args.resume:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before replay")
        torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    revision = subprocess.check_output(["git","-C",str(args.upstream),"rev-parse","HEAD"], text=True).strip()
    receipts = {name: sha for sha,name in (line.split("  ",1) for line in (args.weights/"sha256.log").read_text().splitlines())}
    if revision != REVISION or receipts["llm_ep3.checkpoint"] != BASE_SHA:
        raise ValueError("Unexpected published UniAudio revision or Base")
    cfg, model = load_base(args,local_rank)
    train,frozen = configure_scope(model)
    counts = {module:sum(p.numel() for p in group.values()) for module,group in train.items()}
    frozen_counts = Counter()
    with torch.no_grad():
        for name,param in frozen.items():
            frozen_counts[frozen_group(name)]+=param.numel()
            param.data = param.detach().to(dtype=torch.float16)
    master = [p for group in train.values() for p in group.values()]
    if any(p.dtype != torch.float32 for p in master) or sum(counts.values()) != 652706816:
        raise RuntimeError("Unexpected FP32 generation parameter scope")
    for name,param in frozen.items():
        if name.partition(".")[0] not in FROZEN_MODULES or param.requires_grad:
            raise RuntimeError(f"Unexpected frozen native parameter {name}")
    before = digest_parameters(frozen)
    prompts = native_prompt_bank(args.reca_prompt_bank, args.upstream) if args.reca_prompt_bank else None
    batch, cohort = prepare_inputs(args,cfg,rank,world,device,prompts)
    sharded = FSDP(model, device_id=device, use_orig_params=True,
                   ignored_modules=[getattr(model,name) for name in FROZEN_MODULES],
                   auto_wrap_policy=ModuleWrapPolicy({type(model.decoder.transformer.h[0])}),
                   sharding_strategy=ShardingStrategy.FULL_SHARD,
                   mixed_precision=MixedPrecision(param_dtype=torch.float16,reduce_dtype=torch.float32,
                                                  buffer_dtype=torch.float16,cast_forward_inputs=True)).eval()
    opt = torch.optim.AdamW(optimizer_groups(train),lr=LR,weight_decay=0,foreach=False)
    scope = [p for group in opt.param_groups for p in group["params"]]
    included = {id(p) for p in scope}
    if len(scope)!=len(master) or included!={id(p) for p in master} or included.intersection(map(id,frozen.values())):
        raise RuntimeError("Optimizer group membership differs from generation scope")
    scaler = ShardedGradScaler(init_scale=128.0)
    named = {name:p for group in train.values() for name,p in group.items()}
    local_before = {name:p.detach().cpu().clone() for name,p in named.items()}
    protocol = dict(world_size=world, total_updates=args.updates, layout="full_shard/use_orig_params/block_wrap",
                    upstream=revision, base_sha256=BASE_SHA, codec_sha256=receipts["ReasoningCodec.checkpoint"],
                    manifest_sha256=file_sha(args.manifest), config_sha256=file_sha(args.weights/"llm_config.yaml"),
                    token_files_sha256=hashlib.sha256("".join(
                        file_sha(args.tokens/f"{sample}_{suffix}.pt") for sample in cohort
                        for suffix in ("reason","semantic")).encode("ascii")).hexdigest(),
                    trainable_counts=counts, lr=LR, optimizer="adamw/fp32/foreach_false", seed=SEED)
    if prompts:
        protocol["reca_prompt_bank"] = prompts.protocol
    start_update = 0
    if args.resume:
        shard, start_update = checked_shard(args.resume,rank,protocol)
        cursor, restored_update = restore_checkpoint(shard,named,opt,scaler,dict(protocol,rank=rank))
        if restored_update != start_update or cursor != world*start_update or start_update>=args.updates:
            raise ValueError("Resume cursor differs from the committed FSDP update")
    torch.cuda.synchronize(device)
    load_peak = torch.cuda.max_memory_allocated(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    if rank == 0:
        print("FSDP ready", json.dumps(dict(trainable=counts,frozen=frozen_counts)),flush=True)
    loaded = time.perf_counter()
    records = []
    for step in range(start_update+1,args.updates+1):
        _, packed, local_count, _ = batch[step-1]
        opt.zero_grad(set_to_none=True)
        count = torch.tensor(local_count,device=device,dtype=torch.int64)
        dist.all_reduce(count)
        with torch.autocast("cuda",dtype=torch.float16):
            loss,stats = model_objective(sharded,packed)
        okay = torch.tensor(int(torch.isfinite(loss) and stats["reason_count"]==0 and
                                 stats["reconstruction_count"]==local_count),device=device)
        dist.all_reduce(okay,op=dist.ReduceOp.MIN)
        if not okay.item():
            raise RuntimeError("Nonfinite or misrouted ReCA supervision")
        scaler.scale(loss*(local_count*world/count)).backward()
        old_scale = scaler.get_scale()
        scaler.unscale_(opt)
        norm = sharded.clip_grad_norm_(1.0).item()
        if not math.isfinite(norm):
            raise RuntimeError("Nonfinite FP16 gradient")
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale()<old_scale:
            raise RuntimeError("GradScaler skipped the smoke update")
        nll = torch.tensor(stats["reconstruction_nll_sum"],device=device,dtype=torch.float64)
        dist.all_reduce(nll)
        entry = dict(update=step,supervised_reconstruction_tokens=int(count),reconstruction_nll=nll.item()/int(count),
                     gradient_norm_before_clip=norm,scale=scaler.get_scale())
        records.append(entry)
        if rank == 0:
            print("ReCA update",json.dumps(entry),flush=True)
        if args.checkpoint_after == step:
            checkpoint(args.checkpoint,rank,named,opt,scaler,protocol,step)
            if rank == 0:
                print(f"Checkpoint committed after update {step}",flush=True)
    scopes = audit_writable(train,local_before,device)
    after = digest_parameters(frozen)
    if before != after or any(p.grad is not None or p.requires_grad for p in frozen.values()):
        raise RuntimeError("Frozen encoder or backbone changed")
    torch.cuda.synchronize(device)
    report = dict(rank=rank, gpu=torch.cuda.get_device_name(device), samples=[row[0] for row in batch[start_update:]],
                  frozen_sha256_before=before, frozen_sha256_after=after, frozen_gradients=0,
                  trainable_sha256_after=digest_parameters(named),
                  optimizer_sha256_after=digest_parameters({f"{name}/{key}":value for name,param in named.items()
                      for key,value in opt.state.get(param,{}).items() if isinstance(value,torch.Tensor)}),
                  scaler_state_after=scaler.state_dict(),
                  peak_load_allocated=load_peak, peak_train_allocated=torch.cuda.max_memory_allocated(device),
                  peak_train_reserved=torch.cuda.max_memory_reserved(device), load_seconds=loaded-started)
    if prompts:
        report["reca_prompt_indices"] = [row[3] for row in batch[start_update:]]
    reports = [None]*world
    dist.all_gather_object(reports,report)
    if rank == 0:
        result = dict(world_size=world, micro_batch_per_rank=1, exposures=len(cohort), successful_updates=start_update+len(records),
                      resume_update=start_update, updates_this_process=len(records), training_protocol=protocol,
                      condition=("ReCA / sampled text prompt + true Reasoning to Reconstruction" if prompts
                                 else "ReCA / true Reasoning to Reconstruction"),
                      lr=LR, torch_version=str(torch.__version__),
                      upstream=revision, base_sha256=BASE_SHA, codec_sha256=receipts["ReasoningCodec.checkpoint"],
                      manifest_sha256=file_sha(args.manifest), trainable_counts=counts, frozen_counts=frozen_counts,
                      scope_audit=scopes, steps=records, ranks=reports, ordered_sample_ids=cohort,
                      replicated_fp16_frozen_bytes=2*sum(frozen_counts.values()),
                      sharded_fp32_model_grad_adam_bytes_per_rank=16*sum(counts.values())/world,
                      wall_seconds=time.perf_counter()-started)
        with args.out.open("x",encoding="utf-8") as file:
            json.dump(result,file,indent=2,allow_nan=False)
            file.write("\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("upstream","weights","manifest","tokens","out"):
        parser.add_argument("--"+item,type=lambda path:Path(path).resolve(),required=True)
    parser.add_argument("--updates",type=int,choices=(2,8),default=2)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--checkpoint-after",type=int,default=0)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--reca-prompt-bank", type=Path)
    args = parser.parse_args()
    if (bool(args.checkpoint) != (0<args.checkpoint_after<args.updates) or
            (args.checkpoint and args.resume) or (args.checkpoint_after and not args.checkpoint)):
        parser.error("Save once at an internal update, or resume from a committed directory")
    run(args)

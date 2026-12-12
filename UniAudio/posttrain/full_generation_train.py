"""Train one controlled UniAudio arm with all four native generation modules."""

import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
import uuid

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from ar_training import CODEBOOKS, model_objective, pack_batch, pack_restoration, pack_stream_restoration, restore_checkpoint
from fsdp_checkpoint import checked_shard
from full_generation import configure_scope, optimizer_groups
from full_generation_matrix import (
    AUXILIARY_ARM, BATCH_SIZE, EXPOSURES, RESTORATION, RESTORATION_WEIGHT, TASKS,
    objective_weights, rank_positions, window_tasks,
)
from full_generation_smoke import FROZEN_MODULES, LR, SEED, audit_writable, checkpoint, digest_parameters, load_base
from reca_prompts import native_prompt_bank
from restoration_streams import mask_source_keys, sharded_task_gradient_metrics, snapshot_task_gradients
from run_base_stage import file_sha, jsonl, load_generator, load_tokens
from smoke import BASE_SHA, REVISION


UPDATES = EXPOSURES // BATCH_SIZE
DIAGNOSTIC_STEPS = (1, 64, 128, 192, UPDATES)
BOUNDARIES = ("reason_bos", "reason_eos", "reconstruction_bos", "reconstruction_eos")


def token_pair(directory, sample):
    return tuple(value.T.long() for value in load_tokens(torch, directory, sample))


def prepare(args, cfg, rows, windows):
    import multi_task_inference as native
    from tools.tokenizer.Text2ID.text_tokenizer import TextTokenizer

    tokenizer = TextTokenizer(checkpoint_dir=str(args.upstream / "tools/tokenizer/Text2ID/llama3_2_tokenizer"))
    bank = None
    if args.arm != "t2a":
        bank = native_prompt_bank(args.reca_prompt_bank, args.upstream, tokenizer)
    packer_type = load_generator(native, "TTA", ar_only_imports=True)
    packer = packer_type.__new__(packer_type)
    packer.parallel_number, packer.empty_token = cfg.parallel_number, 0
    packer.special_token_dict = packer.get_special_token()
    tta = native._get_prompt_tensor(
        SimpleNamespace(prompt_text="text-to-audio generation", prompt_json=None), tokenizer, "TTA"
    )
    probes = []
    for window in windows:
        batches = []
        targets = {pos: token_pair(args.tokens, rows[pos]["id"]) for pos in window}
        for task, position in window_tasks(args.arm, window):
            row = rows[position]
            index = None
            keep = None
            if task == "reca" or task in RESTORATION:
                index, prefix = bank.sample(position, SEED)
            else:
                caption = torch.tensor(tokenizer.tokenize(row["caption"]), dtype=torch.long)
                prefix = packer.prepare_AudioGen_task(tta, caption)
            target = targets[position]
            if task in RESTORATION:
                source = token_pair(args.source_tokens, row["id"])
                if args.source_stream == "both":
                    packed = pack_restoration(source, target, prefix, cfg, supervise_reason=task == "restore_both")
                else:
                    packed, keep = pack_stream_restoration(source, target, prefix, cfg, args.source_stream)
            else:
                packed = pack_batch([(*target, prefix, task)], cfg)
            counts = tuple(int((packed[2][:, 1:] == stage).sum()) * CODEBOOKS for stage in (1, 2))
            batches.append((task, packed, counts, index, position, keep))
        probes.append(batches)
    return probes, bank


def update(window, model, optimizer, scaler, device, world, arm, *, diagnostic_scope=None, boundary_cfg=None):
    if arm == AUXILIARY_ARM:
        tasks = ("t2a", "restore_both")
    else:
        tasks = (arm,) if arm in RESTORATION else TASKS
    counts = torch.zeros((len(tasks), 2), device=device, dtype=torch.int64)
    for task, _, active, _, _, _ in window:
        counts[tasks.index(task)] += counts.new_tensor(active)
    dist.all_reduce(counts)
    if arm == AUXILIARY_ARM and not torch.equal(counts[0], counts[1]):
        raise RuntimeError("The auxiliary must supervise both streams of the same target audio")
    tasks_present = int((counts.sum(dim=1) > 0).sum())
    optimizer.zero_grad(set_to_none=True)
    nll = torch.zeros_like(counts, dtype=torch.float64)
    boundary = torch.zeros((len(tasks), len(BOUNDARIES), 3), device=device, dtype=torch.float64)
    sample_counts = counts.new_zeros(len(tasks))
    masked = counts.new_zeros(())
    tta_snapshot = None
    for task, packed, active, _, _, keep in window:
        task_index = tasks.index(task)
        if diagnostic_scope is not None and task == "restore_both" and tta_snapshot is None:
            tta_snapshot = snapshot_task_gradients(diagnostic_scope)
        factor, stage_weights = objective_weights(arm, task, sum(active), counts[task_index], world, tasks_present)
        packed = tuple(tensor.to(device) for tensor in packed)
        attention_keys = keep[:, :-1].to(device) if keep is not None else None
        with mask_source_keys(model, attention_keys), torch.autocast("cuda", dtype=torch.float16):
            loss, stats = model_objective(model, packed, stage_weights, boundary_cfg=boundary_cfg)
        correct_mask = (stats["reason_count"], stats["reconstruction_count"]) == active
        finite = counts.new_tensor(int(correct_mask and torch.isfinite(loss)))
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise RuntimeError("Nonfinite loss or unexpected supervised tokens")
        scaler.scale(loss * factor).backward()
        nll[task_index] += nll.new_tensor([stats["reason_nll_sum"], stats["reconstruction_nll_sum"]])
        if boundary_cfg is not None:
            boundary[task_index] += stats["boundaries"]
            sample_counts[task_index] += packed[0].shape[0]
            if keep is not None:
                masked += int((~keep).sum())

    old_scale = scaler.get_scale()
    scaler.unscale_(optimizer)
    task_gradient = None
    if diagnostic_scope is not None:
        if not tta_snapshot:
            raise RuntimeError("Missing native T2A gradients before the auxiliary task")
        task_gradient = sharded_task_gradient_metrics(
            diagnostic_scope, tta_snapshot, old_scale, RESTORATION_WEIGHT, device
        )
    norm = model.clip_grad_norm_(1.0).item()
    if not math.isfinite(norm):
        raise RuntimeError("Nonfinite gradient at the current exposure window")
    if task_gradient and not math.isclose(task_gradient["reconstructed_norm"], norm, rel_tol=1e-4, abs_tol=1e-6):
        raise RuntimeError("Task gradient reconstruction diverged from FSDP gradient norm")
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < old_scale:
        raise RuntimeError("GradScaler skipped the current exposure window")
    dist.all_reduce(nll)
    metrics = {}
    for task, task_counts, sums in zip(tasks, counts.tolist(), nll.tolist(), strict=True):
        if sum(task_counts):
            metrics[task] = {
                "reason_tokens": task_counts[0], "reconstruction_tokens": task_counts[1],
                "reason_nll": sums[0] / task_counts[0] if task_counts[0] else None,
                "reconstruction_nll": sums[1] / task_counts[1],
            }
    output = dict(tasks=metrics, gradient_norm_before_clip=norm, scale=scaler.get_scale(), lr=LR)
    if boundary_cfg is not None:
        for value in (boundary, sample_counts, masked):
            dist.all_reduce(value)
        for i, task in enumerate(tasks):
            samples = sample_counts[i].item()
            metrics[task]["boundary"] = {
                name: dict(samples=samples, top1=correct / samples, nll=nll_sum / samples,
                           mean_margin_vs_reconstruction_eos=margin / samples)
                for name, (correct, nll_sum, margin) in zip(BOUNDARIES, boundary[i].tolist(), strict=True)
            }
        output.update(task_gradient=task_gradient, masked_source_frames=masked.item())
    return output


def check_tta_replay(batches, path, arm, rank, world):
    """Bind the auxiliary arm to the native T2A batches recorded by its control."""
    digest = hashlib.sha256()
    for window in batches:
        for task, packed, _, _, position, _ in window:
            if task == "t2a":
                digest.update(position.to_bytes(8, "little"))
                for tensor in packed:
                    digest.update(str(tuple(tensor.shape)).encode("ascii") + b"\0")
                    digest.update(tensor.contiguous().numpy().tobytes())
    per_rank = [None] * world
    dist.all_gather_object(per_rank, digest.hexdigest())
    receipt = dict(world_size=world, effective_batch=BATCH_SIZE, t2a_exposures=EXPOSURES, rank_sha256=per_rank)
    matched = [False]
    if rank == 0:
        if arm == "t2a" and not path.exists():
            pending = path.with_suffix(".pending")
            pending.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            pending.replace(path)
        matched[0] = path.is_file() and json.loads(path.read_text(encoding="utf-8")) == receipt
    dist.broadcast_object_list(matched, src=0)
    if not matched[0]:
        raise ValueError("Native T2A batches differ from the paired control")
    return hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("ascii")).hexdigest()


@torch.no_grad()
def verify_source_isolation(window, model, device, stream):
    _, packed, _, _, _, keep = next(row for row in window if row[0] == "restore_both")
    tokens, route, stages = (tensor.to(device) for tensor in packed)
    keep = keep.to(device)
    altered = tokens.clone()
    altered[..., :CODEBOOKS] += (~keep).unsqueeze(-1)
    selected = stages[:, 1:][route[:, 1:, 0]] != 0

    def target_logits(values, keys):
        labels = values[:, 1:, :CODEBOOKS].contiguous()
        with mask_source_keys(model, keys), torch.autocast("cuda", dtype=torch.float16):
            _, logits, _, _ = model(values[:, :-1].contiguous(), labels, route, route & (stages != 0).unsqueeze(-1))
        return logits[selected].float()

    hidden_change = (target_logits(tokens, keep[:, :-1]) - target_logits(altered, keep[:, :-1])).abs().max()
    visible_change = (target_logits(tokens, None) - target_logits(altered, None)).abs().max()
    dist.all_reduce(hidden_change, op=dist.ReduceOp.MAX)
    dist.all_reduce(visible_change, op=dist.ReduceOp.MAX)
    hidden, visible = hidden_change.item(), visible_change.item()
    if not (math.isfinite(hidden) and math.isfinite(visible) and hidden <= 1e-5 < visible):
        raise RuntimeError(f"Source masking isolation failed for {stream}: {hidden=} {visible=}")
    return dict(occluded_max_abs_logit_change=hidden, visible_positive_control_max_abs_change=visible)


def save_rolling(root, rank, named, optimizer, scaler, protocol, step, previous):
    name = [None]
    if rank == 0 and shutil.disk_usage(root).free >= 9 * 2**30:
        name[0] = f"step_{step:04d}-{uuid.uuid4().hex[:8]}"
    dist.broadcast_object_list(name, src=0)
    if name[0] is None:
        raise RuntimeError("Insufficient space for a new complete FSDP checkpoint")
    target = root / name[0]
    checkpoint(target, rank, named, optimizer, scaler, protocol, step)
    if rank == 0:
        pending = root / "LATEST.pending"
        pending.write_text(target.name + "\n", encoding="utf-8")
        pending.replace(root / "LATEST")
        if previous is not None and previous.parent == root and (previous / "COMMITTED.json").is_file():
            shutil.rmtree(previous)
        print(f"Committed checkpoint {target}", flush=True)
    dist.barrier()
    return target


def run(args):
    started = time.perf_counter()
    rank, world, local_rank = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    windows = rank_positions(rank, world, UPDATES)
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if torch.cuda.device_count() != world or torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("Expected one local process per assigned V100")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=12))

    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    receipts = {name: sha for sha, name in (row.split("  ", 1)
                for row in (args.weights / "sha256.log").read_text().splitlines())}
    if revision != REVISION or receipts["llm_ep3.checkpoint"] != BASE_SHA:
        raise ValueError("Unexpected published UniAudio revision or Base")
    rows = jsonl(args.manifest)
    ids = [row["id"] for row in rows]
    if (len(rows) != EXPOSURES or len(set(ids)) != EXPOSURES
            or any(row["position"] != i or not 0 < row["seconds"] <= 10 for i, row in enumerate(rows))):
        raise ValueError("Expected the same ordered 2,048-clip AudioCaps cache")
    if args.source_manifest:
        source_rows = jsonl(args.source_manifest)
        if (len(source_rows) != len(rows) or args.source_tokens == args.tokens
                or any(src["id"] != row["id"] or src["position"] != row["position"]
                       or src["target_audio_sha256"] != row["audio_sha256"]
                       or src["source_sha256"] != row["source_sha256"]
                       for src, row in zip(source_rows, rows, strict=True))):
            raise ValueError("Source Codec manifest does not pair with the target training order")

    cfg, model = load_base(args, local_rank)
    train, frozen = configure_scope(model)
    module_counts = {group: sum(p.numel() for p in params.values()) for group, params in train.items()}
    named = {name: p for group in train.values() for name, p in group.items()}
    if sum(module_counts.values()) != 652706816 or any(p.dtype != torch.float32 for p in named.values()):
        raise ValueError("Unexpected native generation parameter scope")
    with torch.no_grad():
        for name, param in frozen.items():
            if name.partition(".")[0] not in FROZEN_MODULES or param.requires_grad:
                raise ValueError(f"Unexpected frozen parameter {name}")
            param.data = param.detach().to(dtype=torch.float16)
    before = digest_parameters(frozen)
    batches, bank = prepare(args, cfg, rows, windows)
    tta_sha = check_tta_replay(batches, args.tta_pair_receipt, args.arm, rank, world) if args.tta_pair_receipt else None
    strategy = ShardingStrategy.NO_SHARD if world == 1 else ShardingStrategy.FULL_SHARD
    model = FSDP(model, device_id=device, use_orig_params=True,
                 ignored_modules=[getattr(model, name) for name in FROZEN_MODULES],
                 auto_wrap_policy=ModuleWrapPolicy({type(model.decoder.transformer.h[0])}),
                 sharding_strategy=strategy,
                 mixed_precision=MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float32,
                                                buffer_dtype=torch.float16, cast_forward_inputs=True)).eval()
    optimizer = torch.optim.AdamW(optimizer_groups(train), lr=LR, weight_decay=0, foreach=False)
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if len(actual) != len(named) or set(actual) != {id(p) for p in named.values()}:
        raise ValueError("Optimizer parameters differ from the generation whitelist")
    scaler = ShardedGradScaler(init_scale=128.0)
    initial = {name: p.detach().cpu().clone() for name, p in named.items()}
    protocol = dict(arm=args.arm, world_size=world, effective_batch=BATCH_SIZE,
                    total_updates=UPDATES, exposures=EXPOSURES, layout=f"{strategy.name.lower()}/use_orig_params/block_wrap",
                    upstream=REVISION, base_sha256=BASE_SHA, codec_sha256=receipts["ReasoningCodec.checkpoint"],
                    config_sha256=file_sha(args.weights / "llm_config.yaml"), manifest_sha256=file_sha(args.manifest),
                    token_files_sha256=hashlib.sha256("".join(
                        file_sha(args.tokens / f"{sample}_{suffix}.pt") for sample in ids
                        for suffix in ("reason", "semantic")).encode("ascii")).hexdigest(),
                    trainable_counts=module_counts, lr=LR, optimizer="adamw/fp32/foreach_false", seed=SEED,
                    task_counts=Counter(task for task, _ in window_tasks(args.arm, range(EXPOSURES))))
    if tta_sha:
        protocol["tta_input_sha256"] = tta_sha
    if args.arm == AUXILIARY_ARM:
        protocol["restoration_aux_weight"] = RESTORATION_WEIGHT
    if args.source_stream != "both":
        protocol.update(source_stream=args.source_stream, source_slots="zero_payload_and_block_causal_keys",
                        diagnostic_updates=list(DIAGNOSTIC_STEPS))
    if bank:
        protocol["reca_prompt_bank"] = bank.protocol
    if args.source_manifest:
        protocol.update(source_manifest_sha256=file_sha(args.source_manifest),
                        source_tokens_sha256=hashlib.sha256("".join(
                            file_sha(args.source_tokens / f"{sample}_{suffix}.pt") for sample in ids
                            for suffix in ("reason", "semantic")).encode("ascii")).hexdigest(),
                        restoration_loss="global_token_mean_per_stage / sum_active_stages",
                        source_lowpass="native->16000->4000->16000->24000")

    start = 0
    previous = None
    marker = args.checkpoints / "LATEST"
    dist.barrier()
    if marker.is_file():
        name = marker.read_text(encoding="utf-8").strip()
        if not name.startswith("step_") or Path(name).name != name:
            raise ValueError("Invalid rolling checkpoint marker")
        previous = args.checkpoints / name
        shard, start = checked_shard(previous, rank, protocol)
        cursor, restored = restore_checkpoint(shard, named, optimizer, scaler, dict(protocol, rank=rank))
        if (cursor, restored) != (start * BATCH_SIZE, start) or start > args.stop_after:
            raise ValueError("Unexpected resume cursor")
    if rank == 0:
        (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        print("FSDP ready", json.dumps(dict(arm=args.arm, world=world, from_update=start,
                                          scope=module_counts, budget=EXPOSURES)), flush=True)
    if args.source_stream != "both" and args.stop_after == 1:
        isolated = verify_source_isolation(batches[0], model, device, args.source_stream)
        if rank == 0:
            print("Source isolation", json.dumps(isolated, allow_nan=False), flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(start, args.stop_after):
        step = i + 1
        diagnose = args.source_stream != "both" and (step in DIAGNOSTIC_STEPS or step == args.stop_after)
        metrics = update(batches[i], model, optimizer, scaler, device, world, args.arm,
                         diagnostic_scope=train if diagnose else None, boundary_cfg=cfg if diagnose else None)
        if args.source_stream != "both":
            norm = metrics["gradient_norm_before_clip"]
            metrics.update(clipped=norm > 1.0, gradient_norm_after_clip=norm * min(1.0, 1.0 / (norm + 1e-6)))
        if diagnose:
            metrics["module_drift"] = audit_writable(train, initial, device)
        if rank == 0:
            print("Train", json.dumps(dict(arm=args.arm, update=step, exposure=step * BATCH_SIZE,
                                           elapsed=time.perf_counter()-started, **metrics), allow_nan=False), flush=True)
        if step % args.checkpoint_every == 0 or step == args.stop_after:
            previous = save_rolling(args.checkpoints, rank, named, optimizer, scaler, protocol, step, previous)
    scopes = audit_writable(train, initial, device) if start < UPDATES else None
    after = digest_parameters(frozen)
    if before != after or any(p.grad is not None or p.requires_grad for p in frozen.values()):
        raise RuntimeError("A frozen encoder or backbone parameter changed")

    local = dict(rank=rank, frozen_sha256=after, peak_allocated=torch.cuda.max_memory_allocated(device),
                 peak_reserved=torch.cuda.max_memory_reserved(device),
                 prompt_indices=[(position, index) for window in batches
                                 for _, _, _, index, position, _ in window if index is not None])
    reports = [None] * world
    dist.all_gather_object(reports, local)
    if rank == 0:
        report = dict(protocol=protocol, successful_updates=args.stop_after, checkpoint=str(previous),
                      resumed_after=start, scope_audit=scopes, ranks=reports, wall_seconds=time.perf_counter()-started)
        pending = args.out / "result.pending"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        filename = "result.json" if args.stop_after == UPDATES else f"result_step_{args.stop_after:04d}.json"
        pending.replace(args.out / filename)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "weights", "tokens", "manifest", "out", "checkpoints", "reca-prompt-bank"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--arm", choices=(*TASKS, "mix", *RESTORATION, AUXILIARY_ARM), required=True)
    parser.add_argument("--source-manifest", type=lambda p: Path(p).resolve())
    parser.add_argument("--source-tokens", type=lambda p: Path(p).resolve())
    parser.add_argument("--tta-pair-receipt", type=lambda p: Path(p).resolve())
    parser.add_argument("--checkpoint-every", type=int, default=64)
    parser.add_argument("--source-stream", choices=("both", "reason", "reconstruction"), default="both")
    parser.add_argument("--stop-after", type=int, default=UPDATES)
    args = parser.parse_args()
    if not (0 < args.checkpoint_every <= UPDATES and 0 < args.stop_after <= UPDATES
            and args.out.is_dir() and args.checkpoints.is_dir()):
        parser.error("Expected existing arm output directories and a positive checkpoint interval")
    if bool(args.source_manifest) != bool(args.source_tokens) or bool(args.source_manifest) != (args.arm in (*RESTORATION, AUXILIARY_ARM)):
        parser.error("Restoration arms require paired source manifest and source tokens")
    if (args.arm == AUXILIARY_ARM and not args.tta_pair_receipt) or (
        args.tta_pair_receipt and args.arm not in ("t2a", AUXILIARY_ARM)
    ):
        parser.error("The auxiliary arm requires the shared native T2A batch receipt")
    if args.source_stream != "both" and args.arm != AUXILIARY_ARM:
        parser.error("A single source stream requires the existing common-dose auxiliary arm")
    run(args)

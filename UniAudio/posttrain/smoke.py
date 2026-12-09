"""V100 engineering smoke for the official UniAudio AR stack on synthetic tokens."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ar_training import model_objective, pack_batch, restore_checkpoint, save_checkpoint, update


REVISION = "dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c"
BASE_SHA = "2f71136c7410e3958bc32abe7f82854f36f874a06f3fcd7a4a1eb84aa1801330"
SEED = 26061206
TASKS = ("reca", "t2a", "reca", "t2a")


def initialize(args):
    sys.path.insert(0, str(args.upstream))
    import multi_task_inference as native
    from run_base_stage import load_generator, published_metadata_types
    from tools.tokenizer.Text2ID.text_tokenizer import TextTokenizer

    loading = SimpleNamespace(llm_train_config=str(args.weights/"llm_config.yaml"), rank=0,
                              resume=str(args.weights/"llm_ep3.checkpoint"), exp_dir=None, seed=SEED)
    with torch.serialization.safe_globals(published_metadata_types()):
        cfg, model, device = native._load_config_and_llm(loading)
    model.half().eval().requires_grad_(False)
    model.projection.float().requires_grad_(True)
    tokenizer = TextTokenizer(checkpoint_dir=str(args.upstream/"tools/tokenizer/Text2ID/llama3_2_tokenizer"))
    cls = load_generator(native, "TTA", ar_only_imports=True)
    packer = cls.__new__(cls)
    packer.parallel_number, packer.empty_token = cfg.parallel_number, 0
    packer.special_token_dict = packer.get_special_token()
    task_prompt = native._get_prompt_tensor(SimpleNamespace(prompt_text="text-to-audio generation", prompt_json=None),
                                            tokenizer, "TTA")
    caption = torch.tensor(tokenizer.tokenize("Synthetic audio tokens for a training engineering check."), dtype=torch.long)
    prefix = packer.prepare_AudioGen_task(task_prompt, caption)
    rng = torch.Generator().manual_seed(SEED)
    examples = []
    for task in TASKS:
        reason = torch.randint(4096, (63, 8), generator=rng)
        reconstruction = torch.randint(8192, (125, 8), generator=rng)
        sequences = [(reason, reconstruction, prefix if task == "t2a" else None, task)]
        examples.append(tuple(t.to(device) for t in pack_batch(sequences, cfg)))
    return model, examples


def audit_causality(model, packed):
    tokens, route, stage = packed
    later = tokens.clone()
    later[:, -2, :8] = (later[:, -2, :8] - 4110 + 1) % 8192 + 4110

    def native_logits(sequence):
        return model(sequence[:, :-1].contiguous(), sequence[:, 1:, :8].contiguous(), route,
                     route & (stage != 0).unsqueeze(-1))[1]

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        baseline, changed = native_logits(tokens), native_logits(later)
    before = baseline[:-2].float() - changed[:-2].float()
    torch.testing.assert_close(before, torch.zeros_like(before), rtol=0, atol=1e-5)
    return float(before.abs().max())


def run(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("Expose exactly one V100 to this smoke")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before launching the determinism check")
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    shas = {name: digest for digest, name in (row.split("  ", 1) for row in (args.weights/"sha256.log").read_text().splitlines())}
    if revision != REVISION or shas.get("llm_ep3.checkpoint") != BASE_SHA:
        raise ValueError("Unexpected upstream revision or checkpoint receipt")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model, examples = initialize(args)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    load_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    named = {name: param for name, param in model.named_parameters() if param.requires_grad}
    frozen = [(name, parameter, parameter._version) for name, parameter in model.named_parameters() if not parameter.requires_grad]
    if list(named) != ["projection.weight"] or any(parameter.dtype != torch.float16 for _, parameter, _ in frozen):
        raise RuntimeError("Unexpected trainable parameter scope or frozen dtype")
    parameter = named["projection.weight"]
    initial = parameter.detach().clone()
    optimizer = torch.optim.AdamW(named.values(), lr=2e-5, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    protocol = dict(version=1, revision=revision, base_sha256=BASE_SHA, seed=SEED, tasks=list(TASKS),
                    parameter="projection.weight", lr=2e-5, data="synthetic-63-reason-125-reconstruction",
                    precision="frozen FP16 / trainable FP32 / FP16 autocast", optimizer="AdamW", weight_decay=0.0,
                    clip_grad_norm=1.0, scaler_initial_scale=128.0, mode="eval_dropout_off",
                    config_sha256=hashlib.sha256((args.weights/"llm_config.yaml").read_bytes()).hexdigest(),
                    torch_version=str(torch.__version__))
    batch_sha = hashlib.sha256()
    for item in examples:
        for tensor in item:
            batch_sha.update(tensor.cpu().numpy().tobytes())
    protocol["packed_batches_sha256"] = batch_sha.hexdigest()
    (args.out/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    causal_max = audit_causality(model, examples[1])
    mid = args.out/"after_two.pt"
    histories = {}
    for name in ("continuous", "resumed"):
        cursor, updates = (0, 0) if name == "continuous" else restore_checkpoint(mid, named, optimizer, scaler, protocol)
        history = []
        for index in range(cursor, len(examples)):
            record = update(model, examples[index], list(named.values()), optimizer, scaler, True)
            updates += int(record["stepped"])
            expected = (65 * 8 if TASKS[index] == "t2a" else 0, 127 * 8)
            if (record["reason_count"], record["reconstruction_count"]) != expected:
                raise RuntimeError(f"Unexpected supervision for {TASKS[index]}")
            history.append(dict(record, exposure=index+1, updates=updates, task=TASKS[index]))
            print(name, history[-1], flush=True)
            if index == 1:
                save_checkpoint(mid, named, optimizer, scaler, protocol, index+1, updates)
        histories[name] = history
        if name == "continuous":
            expected_weight = parameter.detach().clone()
        else:
            torch.testing.assert_close(parameter, expected_weight, rtol=0, atol=0)
            if history != histories["continuous"][cursor:]:
                raise RuntimeError("Resumed optimizer/scaler trajectory differs")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        probe_loss, probes = model_objective(model, examples[1])
    drift = float((parameter.detach()-initial).norm())
    if updates != len(TASKS) or not drift > 0 or any(param.grad is not None or param._version != version for _, param, version in frozen):
        raise RuntimeError("Expected successful updates confined to projection.weight")
    torch.cuda.synchronize()
    result = dict(protocol=protocol, histories=histories, frozen_parameters=sum(p.numel() for _, p, _ in frozen),
                  trainable_parameters=parameter.numel(), projection_l2_drift=drift, causal_max_abs=causal_max,
                  bit_exact_resumed_parameter=True, resumed_probe_loss=float(probe_loss), resumed_probe_stats=probes,
                  load_seconds=load_seconds, wall_seconds=time.perf_counter()-started, gpu=torch.cuda.get_device_name(),
                  peak_load_allocated_bytes=load_peak, peak_training_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_training_reserved_bytes=torch.cuda.max_memory_reserved())
    (args.out/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("upstream", "weights", "out"):
        parser.add_argument("--"+flag, type=lambda value: Path(value).resolve(), required=True)
    run(parser.parse_args())

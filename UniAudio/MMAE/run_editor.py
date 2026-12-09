"""Run frozen UniAudio's native speech-edit sequence as an environment-editing probe."""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from prepare_smoke import validate_editor
from run_base_stage import file_sha, jsonl, key, load_tokens, published_metadata_types, save_tokens, use_seed, write_json


PROMPT = "Edit the source audio according to the instruction."
MODES = ("source_instruction", "instruction_only")
UPSTREAM_REVISION = "dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c"


def generator_class(upstream):
    name = "evaluation.speech_edit_ss"
    source_path = upstream / "evaluation/speech_edit_ss.py"
    source = source_path.read_text(encoding="utf-8")
    eager = "from tools.tokenizer.ReasoningCodec_film.reason_tokenizer import ReasoningTokenizer"
    if source.count(eager) > 1 or "tokenizer = None" not in source:
        raise ValueError("Unexpected upstream encoder path")
    capture = "                    pre_semantic_token.append(audio_tokens[0:1,:]-self.audio_reason_card)"
    if source.count(capture) != 1 or "torch.stack(pre_semantic_token[1:])" not in source:
        raise ValueError("Unexpected upstream reconstruction loop")
    cut = "\n                    if len(pre_semantic_token) == self.mmae_frame_budget + 1:\n                        break"
    source = source.replace(eager, "").replace(capture, capture+cut)
    spec = importlib.util.spec_from_file_location(name, source_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, source_path, "exec"), module.__dict__)
    return module.Generator


def generate(generator, task_prompt, row, source_tokens):
    instruction = torch.tensor(generator._text_tokenizer.tokenize(row["instruction"]), dtype=torch.long)
    fields = {"text_seq": instruction}
    if source_tokens is not None:
        fields.update(reason_seq_1=source_tokens[0], semantic_seq_1=source_tokens[1])
    keys = list(fields)
    types = ["text", *(["audio"] * (len(keys)-1))]
    prefix, mask = generator.get_condition_seq(fields, keys, types, task_prompt)
    audio_count = int(mask[:, 0].sum())
    expected = sum(t.shape[1]+2 for t in source_tokens) if source_tokens is not None else 0
    if expected != audio_count or not torch.all((mask.sum(1)==1) | (mask.sum(1)==8)):
        raise ValueError(f"Unexpected source routing for {row['id']}")
    if len(prefix) + 500 > 2048:
        raise ValueError(f"Source prefix exceeds the native context budget for {row['id']}")
    generator.mmae_frame_budget = (row["target_samples_24k"]+1919)//1920
    tokens = generator.generate_audio(task_prompt, task_name="speech_edit", d=fields, keys=keys,
                                      types=types, temperature=0.9, topk=50, cfg_scale=1.0)
    return tokens, dict(audio_prefix_frames=audio_count, prefix_frames=len(prefix),
                        reconstruction_frame_cap=generator.mmae_frame_budget,
                        prefix_sha256=hashlib.sha256(prefix.numpy().tobytes()+mask.numpy().tobytes()).hexdigest())


def run(args):
    import subprocess

    rev = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if rev != UPSTREAM_REVISION:
        raise ValueError(f"Unexpected UniAudio revision {rev}")
    rows = jsonl(args.manifest)
    for row in rows:
        validate_editor(row)
    if len({key(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate output sample IDs")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    sys.path.insert(0, str(args.upstream))
    import multi_task_inference as native

    task = SimpleNamespace(llm_train_config=str(args.weights/"llm_config.yaml"), rank=0,
                           resume=str(args.weights/"llm_ep3.checkpoint"), exp_dir=None, seed=260204683)
    sha = next(line.split()[0] for line in (args.weights/"sha256.log").read_text().splitlines() if line.endswith("llm_ep3.checkpoint"))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"protocol.json", dict(label="experimental environmental adaptation of speech_edit",
                upstream=rev, weight_sha256=sha, manifest_sha256=file_sha(args.manifest), prompt=PROMPT,
                dtype="float16", temperature=0.9, topk=50, cfg=1.0, mode=args.mode, overall_max_frames=500,
                arm=args.arm or "base", adapter_sha256=file_sha(args.adapter) if args.adapter else None))
    start = time.perf_counter()
    cls = generator_class(args.upstream)
    with torch.serialization.safe_globals(published_metadata_types()):
        config, model, _ = native._load_config_and_llm(task)
    model.half().eval()
    if args.adapter:
        from lora import load_inference_adapter

        model = load_inference_adapter(model, args.adapter, args.arm, sha)
    generator = cls(model, config, audio_tokenizer_config=None, audio_model_path=None,
                    text_tokenizer_path=str(args.upstream/"tools/tokenizer/Text2ID/llama3_2_tokenizer"), is_cfg=False)
    prompt = torch.tensor(generator._text_tokenizer.tokenize(PROMPT), dtype=torch.long)
    tokens = args.out/"tokens"
    tokens.mkdir()
    with (args.out/"results.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stem = key(row["id"])
            seed = use_seed(torch, row["id"])
            try:
                source = load_tokens(torch, args.source_tokens, stem) if args.mode == "source_instruction" else None
                result, trace = generate(generator, prompt, row, source)
                entry = dict(status="ok", token_frames=save_tokens(torch, tokens, stem, result), **trace)
            except (RuntimeError, ValueError, FileNotFoundError, IndexError) as exc:
                entry = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
            stream.write(json.dumps(dict(entry, id=row["id"], seed=seed), ensure_ascii=False)+"\n")
            stream.flush()
            print(row["id"], entry["status"], entry.get("error", ""), flush=True)
    write_json(args.out/"summary.json", dict(rows=len(rows), seconds=time.perf_counter()-start,
               peak_allocated=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("upstream", "weights", "manifest", "out"):
        parser.add_argument("--"+field, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--source-tokens", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--arm", choices=("reca", "t2a", "mix"))
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if (args.mode == "source_instruction") != (args.source_tokens is not None):
        parser.error("Only the source-conditioned editor receives source token files")
    if (args.arm is None) != (args.adapter is None):
        parser.error("Provide both the adapter checkpoint and its training arm")
    run(args)

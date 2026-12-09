"""Run one manifest-driven stage using pinned upstream UniAudio inference."""

import argparse
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import os
import random
import re
import runpy
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from prepare_base_data import SEED, file_sha, jsonl


TEXT_GENERATION = ("TTA", "TTM")
UNDERSTANDING = ("audio_caption", "music_caption", "audio_understanding")
TARGET_SECONDS = 10
CODEC_SAMPLE_RATE = 24_000
RECONSTRUCTION_FRAME_RATE = 12.5
MAX_RECONSTRUCTION_FRAMES = int(TARGET_SECONDS * RECONSTRUCTION_FRAME_RATE)


def key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", value) or value in {".", ".."}:
        raise ValueError(f"Invalid sample ID: {value!r}")
    return value.replace(":", "_")


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def use_seed(torch, sample_id):
    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{sample_id}".encode()).digest()[:4], "big")
    random.seed(seed)
    torch.manual_seed(seed)
    return seed


def codec_config(args, yaml):
    source = args.upstream / "tools/tokenizer/ReasoningCodec_film/infer_config.yaml"
    config = yaml.safe_load(source.read_text())
    locations = dict(transformer_diffusion_config="model_config.json", sq_config="sqcodec_config.yaml",
                     sq_resume="sqcodec.pth", whisper_path="whisper-medium", prompt_path="prompt.json",
                     best_rq_ckpt="music_ssl.pt", wav_lm_path="wavlm")
    for name, location in locations.items():
        config[name] = str(args.weights / location)
    path = args.out / "codec_config.yaml"
    with path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=True)
    return path


def load_tokens(torch, directory, stem):
    return tuple(torch.load(directory / f"{stem}_{name}.pt", map_location="cpu", weights_only=True)
                 for name in ("reason", "semantic"))


def save_tokens(torch, directory, stem, tokens):
    counts = {}
    for name, value, limit in zip(("reason", "semantic"), tokens, (4110, 8206), strict=True):
        if value.ndim != 2 or value.shape[0] != 8 or value.shape[1] == 0 or value.is_floating_point():
            raise ValueError(f"Invalid {name} tokens for {stem}: {value.shape} {value.dtype}")
        if value.min() < 0 or value.max() >= limit:
            raise ValueError(f"Out-of-range {name} tokens for {stem}")
        torch.save(value.cpu(), directory / f"{stem}_{name}.pt")
        counts[name] = value.shape[1]
    return counts


def check_manifest(rows, args):
    if not rows or len({key(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Manifest needs a unique, nonempty sample ID set")
    if args.stage in ("infer", "decode") and args.task in TEXT_GENERATION:
        if any(set(row) != {"id", "caption"} or not isinstance(row["caption"], str)
               or not row["caption"].strip() for row in rows):
            raise ValueError("Text generation accepts a manifest containing only id and caption")


def prepare_qa_options(row):
    options = []
    for index, value in enumerate(row["choices"]):
        if value is None or not value.strip():
            continue
        choice = value.strip()
        options.append(choice if re.match(r"^\([A-Z]\)", choice) else f"({chr(65 + index)}) {choice}")
    answer = row["answer"]
    if row.get("dataset") == "development" and row.get("domain") == "qa":
        normalized = answer.strip().casefold()
        matches = [choice for choice in options if normalized in
                   (choice.casefold(), choice[3:].strip().casefold(), choice[:3].casefold())]
        if len(matches) != 1:
            raise ValueError(f"Development QA answer does not resolve to one option: {row['id']}")
        answer = matches[0]
    return options, answer


def adapt_codec_autocast(precision):
    name = "tools.tokenizer.ReasoningCodec_film.reason_tokenizer"
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None or name in sys.modules:
        raise RuntimeError("Could not isolate the upstream codec module's autocast settings")
    path = Path(spec.origin)
    source = path.read_text(encoding="utf-8")
    if source.count("dtype=torch.bfloat16") != 4:
        raise RuntimeError("Unexpected upstream codec source, recheck the pinned revision")
    replacement = "dtype=torch.float16" if precision == "float16" else "enabled=False"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source.replace("dtype=torch.bfloat16", replacement), str(path), "exec"), module.__dict__)


def published_metadata_types():
    # PyTorch 2.6 defaults to weights_only. These metadata types occur in the pinned assets.
    import datetime
    from collections import defaultdict
    from typing import Any

    import numpy as np
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    types = [np.dtype, np.core.multiarray.scalar, datetime.timedelta, defaultdict, Any, int, list, dict,
             ContainerMetadata, Metadata, DictConfig, ListConfig, AnyNode]
    types.extend(type(np.dtype(name)) for name in ("float32", "float64", "int32", "int64", "bool"))
    return types


@contextmanager
def fairseq_python310_defaults(enabled):
    if not enabled:
        yield
        return
    # Apply Python 3.10's dataclass rule only while importing legacy Fairseq in this worker.
    original = dataclasses._get_field
    source = inspect.getsource(original)
    old_check = "f.default.__class__.__hash__ is None"
    if sys.version_info[:2] != (3, 11) or source.count(old_check) != 1:
        raise RuntimeError("Unexpected legacy Fairseq compatibility environment")
    scope = dict(vars(dataclasses))
    replacement = "isinstance(f.default, (list, dict, set))"
    exec(compile(source.replace(old_check, replacement), "<python310-dataclass-defaults>", "exec"), scope)
    dataclasses._get_field = scope["_get_field"]
    try:
        yield
    finally:
        dataclasses._get_field = original


def limit_reconstruction_frames(source):
    append = "                    pre_semantic_token.append(audio_tokens[0:1,:]-self.audio_reason_card)"
    if source.count(append) != 1 or source.count("torch.stack(pre_semantic_token[1:])") != 1:
        raise RuntimeError("Unexpected upstream text generation loop")
    # Upstream drops the first semantic token (BOS) before returning.
    stop = f"\n                    if len(pre_semantic_token) == {MAX_RECONSTRUCTION_FRAMES + 1}:\n                        break"
    return source.replace(append, append + stop)


def load_generator(native, task, ar_only_imports):
    if not ar_only_imports and task not in TEXT_GENERATION:
        return native._get_generator_class(task)
    files = {"TTA": "audiogen_task", "TTM": "musicgen_task", "audio_caption": "audio_music_caption_task",
             "music_caption": "audio_music_caption_task", "audio_understanding": "audio_understanding"}
    name = f"evaluation.{files[task]}"
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"Upstream generator is missing: {name}")
    source = Path(spec.origin).read_text(encoding="utf-8")
    if ar_only_imports:
        # These generators return None from load_audio_tokenizer.
        eager_import = "from tools.tokenizer.ReasoningCodec_film.reason_tokenizer import ReasoningTokenizer"
        if source.count(eager_import) != 1 or "tokenizer = None" not in source:
            raise RuntimeError(f"Cannot verify the unused upstream codec import in {name}")
        source = source.replace(eager_import, "")
    if task in TEXT_GENERATION:
        source = limit_reconstruction_frames(source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, spec.origin, "exec"), module.__dict__)
    return module.Generator


def make_step(args):
    import torch
    import yaml

    sys.path.insert(0, str(args.upstream))
    import multi_task_inference as native

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Smoke expects one visible V100")
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    tokens_dir = args.out / "tokens"
    if args.stage == "encode" or (args.stage == "infer" and args.task in TEXT_GENERATION):
        tokens_dir.mkdir()

    if args.stage in ("encode", "decode"):
        setup = SimpleNamespace(codec_config=str(codec_config(args, yaml)), codec_ckpt=str(args.weights / "ReasoningCodec.checkpoint"))
        with fairseq_python310_defaults(args.legacy_fairseq), torch.serialization.safe_globals(published_metadata_types()):
            adapt_codec_autocast(args.precision)
            codec = native._load_codec(setup, device)
        text_decode = args.stage == "decode" and args.task in TEXT_GENERATION
        if text_decode and (codec.sample_rate != CODEC_SAMPLE_RATE or codec.rec_frame_rate != RECONSTRUCTION_FRAME_RATE):
            raise RuntimeError("Codec sample rate or reconstruction frame rate differs from the scoring protocol")
        def codec_step(row, stem):
            if args.stage == "encode":
                if file_sha(Path(row["audio"])) != row["audio_sha256"]:
                    raise ValueError("Source audio hash differs from manifest")
                tokens = codec.tokenize(row["audio"], return_reasoning_text=False)
                return dict(token_frames=save_tokens(torch, tokens_dir, stem, tokens))
            import soundfile as sf
            _, reconstruction = load_tokens(torch, args.input_tokens, stem)
            duration = {}
            if text_decode:
                if not 1 <= reconstruction.shape[-1] <= MAX_RECONSTRUCTION_FRAMES:
                    raise ValueError(f"Text generation token stream exceeds the 10-second budget for {stem}")
                duration = dict(generation_target_seconds=TARGET_SECONDS, reconstruction_frames=reconstruction.shape[-1])
            audio = codec.detokenize_no_reason(reconstruction, return_reasoning_text=False, steps=args.codec_steps)
            if audio.ndim != 2 or not audio.numel() or not torch.isfinite(audio).all() or audio.abs().amax() < 1e-7:
                raise ValueError(f"Invalid decoded audio for {stem}")
            path = args.out / f"{stem}.wav"
            sf.write(path, audio.cpu().float().T.numpy(), codec.sample_rate, subtype="FLOAT")
            return dict(wav=str(path), wav_sha256=file_sha(path), sample_rate=codec.sample_rate, frames=audio.shape[-1], **duration)

        return torch, codec_step

    tokenizer_path = args.upstream / "tools/tokenizer/Text2ID/llama3_2_tokenizer"
    native_args = SimpleNamespace(llm_train_config=str(args.weights / "llm_config.yaml"), rank=0,
                                  resume=str(args.weights / args.checkpoint), exp_dir=None, seed=SEED)
    with torch.serialization.safe_globals(published_metadata_types()):
        config, model, _ = native._load_config_and_llm(native_args)
    if args.precision == "float16":
        model.half()
    model.eval()
    from collections import Counter
    counts = Counter()
    for name, param in model.named_parameters():
        counts[name.split(".")[0]] += param.numel()
    write_json(args.out / "parameters.json", dict(counts, total=sum(counts.values())))
    generator = load_generator(native, args.task, args.ar_only_imports)(
        model, config, audio_tokenizer_config=None, audio_model_path=None,
        text_tokenizer_path=str(tokenizer_path), is_cfg=False)
    tokenizer = generator._text_tokenizer
    task_prompt = native._get_prompt_tensor(SimpleNamespace(prompt_text=args.prompt, prompt_json=None), tokenizer, args.task)
    qa_tools = None
    if args.task == "audio_understanding":
        qa_tools = runpy.run_path(str(args.upstream.parents[1] / "runs/Benchmark/MMAU/evaluate.py"))

    def llm_step(row, stem):
        if args.task in TEXT_GENERATION:
            caption = torch.tensor(tokenizer.tokenize(row["caption"]), dtype=torch.long)
            prefix, prefix_mask = generator.prepare_AudioGen_task(task_prompt, caption)
            tokens = generator.generate_audio(task_prompt, task_name=args.task, text_token=caption,
                                              temperature=args.temperature, topk=args.topk, cfg_scale=1.0)
            return dict(token_frames=save_tokens(torch, tokens_dir, stem, tokens),
                        prefix_sha256=hashlib.sha256(prefix.numpy().tobytes() + prefix_mask.numpy().tobytes()).hexdigest(),
                        reason_sha256=hashlib.sha256(tokens[0].cpu().numpy().tobytes()).hexdigest(),
                        reconstruction_sha256=hashlib.sha256(tokens[1].cpu().numpy().tobytes()).hexdigest())
        reason, reconstruction = (token.long() for token in load_tokens(torch, args.input_tokens, stem))
        if args.task != "audio_understanding":
            prediction = generator.generate_audio_caption(task_prompt, task_name=args.task,
                                                          reason_token=reason.T, semantic_token=reconstruction.T,
                                                          temperature=args.temperature, topk=1, cfg_scale=1.0)
        else:
            options, answer = prepare_qa_options(row)
            question = qa_tools["build_prompt"](dict(row, choices=options))
            parts = dict(text_seq_question=torch.tensor(tokenizer.tokenize(question), dtype=torch.long),
                         reason_seq=reason, semantic_seq=reconstruction)
            prediction = generator.generate_answer(task_prompt, task_name=args.task, d=parts, keys=list(parts),
                                                   types=["text", "audio", "audio"], temperature=args.temperature,
                                                   topk=1, cfg_scale=1.0)
        if not isinstance(prediction, str) or not prediction.strip():
            raise ValueError(f"Empty model response for {stem}")
        if qa_tools is not None:
            accuracy = int(qa_tools["string_match"](answer, prediction, options))
            return dict(prediction=prediction, accuracy=accuracy)
        return dict(prediction=prediction)

    return torch, llm_step


def run(args):
    rows = jsonl(args.manifest)
    check_manifest(rows, args)
    if args.stage == "decode" or args.stage == "infer" and args.task in UNDERSTANDING:
        if args.input_tokens is None:
            raise ValueError("--input-tokens is required for decoding and understanding")
    args.out.mkdir(parents=True, exist_ok=False)
    config = {field: str(value) if isinstance(value, Path) else value for field, value in vars(args).items()}
    if args.task in TEXT_GENERATION:
        config.update(generation_target_seconds=TARGET_SECONDS, max_reconstruction_frames=MAX_RECONSTRUCTION_FRAMES)
    weight_log = args.weights / "sha256.log"
    weights = {}
    for line in weight_log.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in weights and weights[name] != digest:
            raise ValueError(f"Multiple digests recorded for {name}")
        weights[name] = digest
    checkpoint = args.checkpoint if args.stage == "infer" else "ReasoningCodec.checkpoint"
    write_json(args.out / "protocol.json", dict(config, manifest_sha256=file_sha(args.manifest), seed_base=SEED,
                                               weight_sha256=weights[checkpoint], weights_log_sha256=file_sha(weight_log)))
    begin = time.perf_counter()
    torch, step = make_step(args)
    load_seconds = time.perf_counter() - begin
    failed = 0
    with torch.inference_mode(), (args.out / "results.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            seed = use_seed(torch, row["id"])
            start = time.perf_counter()
            try:
                record = dict(status="ok", **step(row, key(row["id"])))
            except (RuntimeError, ValueError, FileNotFoundError) as exc:
                failed += 1
                record = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
            record.update(id=row["id"], seconds=time.perf_counter() - start, seed=seed)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(record["id"], record["status"], f"{record['seconds']:.3f}s", flush=True)
    summary = dict(rows=len(rows), failed=failed, load_seconds=load_seconds, total_seconds=time.perf_counter() - begin,
                   peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                   visible_gpu_id=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    write_json(args.out / "summary.json", summary)
    return int(failed > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["encode", "infer", "decode"])
    parser.add_argument("--task", choices=TEXT_GENERATION + UNDERSTANDING + ("reconstruction",), required=True)
    for argument in ("upstream", "weights", "manifest", "out"):
        parser.add_argument(f"--{argument}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--input-tokens", type=Path)
    parser.add_argument("--checkpoint", default="llm_ep3.checkpoint", choices=["llm_ep2.checkpoint", "llm_ep3.checkpoint"])
    parser.add_argument("--prompt", default="")
    parser.add_argument("--precision", choices=["float16", "float32"], default="float16")
    parser.add_argument("--ar-only-imports", action="store_true", help="Avoid unused codec package imports in the AR phase")
    parser.add_argument("--legacy-fairseq", action="store_true", help="Use the Python 3.10 dataclass rule during codec startup on Python 3.11")
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--codec-steps", type=int, default=25)
    opts = parser.parse_args()
    if opts.stage == "infer" and (not opts.prompt.strip() or opts.task == "reconstruction"):
        parser.error("infer requires an AR task and a fixed --prompt")
    if opts.ar_only_imports and opts.stage != "infer":
        parser.error("--ar-only-imports is supported only during AR inference")
    if opts.legacy_fairseq and opts.stage == "infer":
        parser.error("--legacy-fairseq is supported only during codec startup")
    sys.exit(run(opts))

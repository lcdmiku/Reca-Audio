"""Run unmodified official MMAE evaluation against a local FP16 Qwen3-Omni transport."""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
import librosa
import torch
import transformers


QWEN_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"
MODES = ("copy", "source_instruction", "instruction_only")


class Judge:
    def __init__(self, path, batch, capacity_gib):
        from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        devices = torch.cuda.device_count()
        if devices < 3 or any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(devices)):
            raise ValueError("This FP16 judge recipe expects at least three visible V100 devices")
        torch.manual_seed(260607229)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        cfg = Qwen3OmniMoeConfig.from_pretrained(path, local_files_only=True)
        cfg.enable_audio_output = False
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.model, info = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            path, config=cfg, local_files_only=True, dtype=torch.float16,
            device_map="balanced", max_memory={i:f"{capacity_gib}GiB" for i in range(devices)},
            attn_implementation="sdpa", output_loading_info=True,
        )
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError(f"Missing or incompatible Thinker weights: {info}")
        if any(device in ("disk", "cpu") for device in self.model.hf_device_map.values()):
            raise ValueError(f"Judge did not fit entirely on V100 devices: {self.model.hf_device_map}")
        self.model.eval()
        self.queue = asyncio.Queue()
        self.batch = batch
        self.requests = 0
        self.errors = []
        self.asset_summary = dict(transformers=transformers.__version__, torch=torch.__version__,
             checkpoint_revision=QWEN_REVISION, checkpoint_hashfile=hashlib.sha256((path/"SHA256SUMS").read_bytes()).hexdigest(),
             dtype=str(self.model.dtype), visible_devices=devices, model_device_map=self.model.hf_device_map,
             backend="Transformers FP16 math SDPA", audio_output=False, max_memory_gib=capacity_gib,
             tokenizer_padding_side=self.processor.tokenizer.padding_side,
             loaded_bytes_by_gpu=[torch.cuda.memory_allocated(i) for i in range(devices)],
             unexpected_non_thinker_weights=len(info["unexpected_keys"]))
        print("Judge loaded", json.dumps(self.asset_summary), flush=True)

    @staticmethod
    def convert(payload):
        conversation, audios = [], []
        for message in payload["messages"]:
            parts = message["content"]
            if isinstance(parts, str):
                conversation.append(dict(role=message["role"], content=parts))
                continue
            content = []
            for part in parts:
                if part["type"] == "text":
                    content.append(part)
                elif part["type"] == "audio_url":
                    url = part["audio_url"]["url"]
                    header, encoded = url.split(",", 1)
                    if not header.startswith("data:audio/") or not header.endswith(";base64"):
                        raise ValueError("Judge expects the official embedded audio transport")
                    waveform, _ = librosa.load(io.BytesIO(base64.b64decode(encoded, validate=True)), sr=16000, mono=True)
                    if not waveform.size:
                        raise ValueError("Empty decoded rubric audio")
                    audios.append(waveform)
                    content.append(dict(type="audio", audio="<local audio>"))
                else:
                    raise ValueError(f"Unexpected rubric part {part['type']}")
            conversation.append(dict(role=message["role"], content=content))
        return conversation, audios

    @torch.inference_mode()
    def generate(self, batch):
        examples = [self.convert(payload) for payload in batch]
        conversations = [conversation for conversation, _ in examples]
        audio = [wave for _, sounds in examples for wave in sounds]
        texts = self.processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=False)
        batch_input = self.processor(text=texts, audio=audio or None, padding=True, return_tensors="pt",
                                     use_audio_in_video=False)
        batch_input = batch_input.to(self.model.device).to(self.model.dtype)
        result = self.model.generate(**batch_input, return_audio=False, thinker_return_dict_in_generate=True,
                                     use_audio_in_video=False, thinker_do_sample=True,
                                     thinker_temperature=float(batch[0]["temperature"]),
                                     thinker_top_k=0, thinker_top_p=1.0,
                                     thinker_max_new_tokens=int(batch[0]["max_tokens"]))
        text = result[0] if isinstance(result, tuple) else result
        ids = text.sequences if hasattr(text, "sequences") else text
        return self.processor.batch_decode(ids[:, batch_input["input_ids"].shape[1]:],
                                           skip_special_tokens=True, clean_up_tokenization_spaces=False)

    async def handle(self, request):
        payload = await request.json()
        if payload.get("temperature") != 0.7 or payload.get("max_tokens") != 4096:
            raise web.HTTPBadRequest(text="MMAE judge decoding request drift")
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((payload, future))
        try:
            output = await future
        except Exception as exc:
            raise web.HTTPInternalServerError(text=f"{type(exc).__name__}: {exc}") from exc
        return web.json_response({"choices": [{"message": {"content": output}}]})

    async def worker(self):
        while True:
            group = [await self.queue.get()]
            await asyncio.sleep(.08)
            while len(group) < self.batch and not self.queue.empty():
                group.append(self.queue.get_nowait())
            active = [(payload, future) for payload, future in group if not future.done()]
            if not active:
                continue
            try:
                started = time.monotonic()
                texts = await asyncio.to_thread(self.generate, [payload for payload, _ in active])
                if len(texts) != len(active):
                    raise ValueError("Unexpected answer count from local Judge")
                self.requests += len(texts)
                print(f"Judge completed {len(texts)} responses in {time.monotonic()-started:.1f}s; "
                      f"total={self.requests}", flush=True)
                for (_, future), output in zip(active, texts, strict=True):
                    if not future.done():
                        future.set_result(output)
            except Exception as exc:
                print(type(exc).__name__, str(exc)[:500], flush=True)
                self.errors.append(dict(error=f"{type(exc).__name__}: {exc}", affected_requests=len(active)))
                for _, future in active:
                    if not future.done():
                        future.set_exception(exc)


def skim(path, expected):
    by_rubric = [json.loads(row) for row in (path/"results.jsonl").read_text().splitlines()]
    samples = json.loads((path/"per_sample.json").read_text())
    if len(samples) != expected or len({r["sample_id"] for r in samples}) != expected:
        raise ValueError("Unexpected MMAE score coverage")
    taxonomy = json.loads((path/"taxonomy.json").read_text())["overall"]
    return dict(taxonomy, rubrics=len(by_rubric), usable_votes=sum(len(r["scores"]) for r in by_rubric),
                total_attempts=sum(r["attempts"] for r in by_rubric),
                rubrics_with_under_3_votes=sum(len(r["scores"]) < 3 for r in by_rubric),
                failed_predictions=sum(not r["has_prediction"] for r in samples),
                Rubrics_referencing_audio=sum(bool(r.get("audio_map")) for r in by_rubric))


async def run(args):
    sys.path.insert(0, str(args.official))
    from eval.score import run as official

    if (args.checkpoint/"COMPLETE").read_text().strip() != QWEN_REVISION:
        raise ValueError("Judge download not fully verified")
    preflight = None
    if args.preflight_report is not None:
        receipt = json.loads(args.preflight_report.read_text())
        preflight = receipt["arms"]["judge_smoke"]
        if (receipt["judge"]["checkpoint_revision"] != QWEN_REVISION
                or preflight["rubrics_with_under_3_votes"] or not preflight["Rubrics_referencing_audio"]):
            raise ValueError("Saved judge interface check does not cover valid audio rubric votes")
    args.out.mkdir(parents=True, exist_ok=False)
    judge = Judge(args.checkpoint, args.batch, args.capacity_gib)
    app = web.Application(client_max_size=32*1024**2)
    app.router.add_post("/v1/chat/completions", judge.handle)
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    backend = asyncio.create_task(judge.worker())
    overall = {"judge_smoke": preflight} if preflight else {}
    try:
        stages = [] if preflight else [("judge_smoke", "copy", 1, 1)]
        if not args.interface_only:
            stages.extend((mode, mode, args.limit, args.concurrency) for mode in args.modes)
        for name, mode, limit, concurrency in stages:
            out = args.out/name
            await official(SimpleNamespace(audio_root=str(args.audio_root), metadata=str(args.meta),
                predictions=str(args.predictions/f"{mode}.json"), limit=limit, index=None,
                base_urls=f"http://127.0.0.1:{port}/v1", model="Qwen3Omni-Instruct",
                timeout=args.timeout, max_attempts=10, concurrency=concurrency, retries=3, output_dir=str(out)))
            stats = skim(out, limit)
            overall[name] = stats
            print(name,stats,flush=True)
            if name == "judge_smoke" and (stats["rubrics_with_under_3_votes"] or not stats["Rubrics_referencing_audio"]):
                raise RuntimeError("Qwen judge smoke did not yield adequate valid audio rubric votes")
    finally:
        backend.cancel()
        await asyncio.gather(backend, return_exceptions=True)
        await runner.cleanup()
        report = dict(arms=overall, judge=judge.asset_summary, transport_errors=judge.errors,
                      config=dict(metadata_sha256=hashlib.sha256(args.meta.read_bytes()).hexdigest(),
                                  judge_seed=260607229, batch=args.batch, concurrency=args.concurrency,
                                  preflight_report=str(args.preflight_report) if args.preflight_report else None,
                                  temperature=0.7, top_k_disabled=True, top_p=1.0,
                                  max_new_tokens=4096, max_rubric_attempts=10, timeout_seconds=args.timeout),
                      judge_requests=judge.requests,
                      peak_allocated=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())])
        (args.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "official", "meta", "audio-root", "predictions", "out"):
        parser.add_argument("--"+flag, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int, default=20, help="Number of frozen items for each scored arm")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--capacity-gib", type=int, default=24)
    parser.add_argument("--interface-only", action="store_true")
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--modes", nargs="+", choices=(*MODES, "reca", "t2a", "mix", "restore_reconstruction",
                                                      "restore_both", "t2a_restore_aux", "t2a_restore_reason",
                                                      "t2a_restore_reconstruction"), default=MODES)
    opts = parser.parse_args()
    if opts.limit <= 0:
        parser.error("--limit must be positive")
    if len(set(opts.modes)) != len(opts.modes):
        parser.error("Judge modes must be unique")
    asyncio.run(run(opts))

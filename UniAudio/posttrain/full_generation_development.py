"""Run frozen development inputs against a generation-only terminal export."""

import argparse
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import torch

from dev_lora import generate as generate_tta, teacher
from export_generation import apply_export
from full_generation_inference_smoke import generate_edit
from full_generation_smoke import load_base
from run_base_stage import file_sha, jsonl, key, load_generator
from smoke import BASE_SHA, REVISION


def write(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(path.parent.name, row["id"], row.get("status", "ok"), row.get("error", ""), flush=True)


def check_generated(out, expected):
    records = jsonl(out / "ar/results.jsonl")
    if ([row["id"] for row in records] != [row["id"] for row in expected]
            or any(row["status"] not in ("ok", "failed") for row in records)):
        raise ValueError(f"Cannot reuse incomplete AR records in {out}")
    for row in records:
        if row["status"] == "ok":
            stem = key(row["id"])
            for stream in ("reason", "semantic"):
                if not (out / "ar/tokens" / f"{stem}_{stream}.pt").is_file():
                    raise ValueError(f"Missing generated token file for {row['id']}")


def run(args):
    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    receipt = json.loads(args.generation.with_name("receipt.json").read_text(encoding="utf-8"))
    if (revision != REVISION or receipt["base_sha256"] != BASE_SHA or receipt["update"] != 256
            or receipt["exposure"] != 2048 or file_sha(args.generation) != receipt["export_sha256"]):
        raise ValueError("Expected a verified terminal full-generation export")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("Expected one allocated V100")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    start = time.perf_counter()
    cfg, model = load_base(args, 0)
    from tools.tokenizer.Text2ID.text_tokenizer import TextTokenizer
    import multi_task_inference as native

    apply_export(model, args.generation, BASE_SHA)
    model.half().eval().requires_grad_(False)
    tokenizer = TextTokenizer(checkpoint_dir=str(args.upstream / "tools/tokenizer/Text2ID/llama3_2_tokenizer"))
    prompt = native._get_prompt_tensor(
        SimpleNamespace(prompt_text="text-to-audio generation", prompt_json=None), tokenizer, "TTA"
    )
    task_class = load_generator(native, "TTA", ar_only_imports=True)
    packer = task_class.__new__(task_class)
    packer.parallel_number, packer.empty_token = cfg.parallel_number, 0
    packer.special_token_dict = packer.get_special_token()

    tta, edit = jsonl(args.tta), jsonl(args.edit)
    for rows in (tta, edit):
        if not rows or len({key(r["id"]) for r in rows}) != len(rows):
            raise ValueError("Expected unique nonempty inputs")
    if any(set(r) != {"id", "caption"} for r in tta):
        raise ValueError("T2A generation accepts only ID and caption")

    protocol = dict(
        arm=args.arm, upstream=revision, base_sha256=BASE_SHA, generation_sha256=receipt["export_sha256"],
        tta_sha256=file_sha(args.tta), edit_sha256=file_sha(args.edit), cfg=1.0, topk=50, temperature=0.9,
        dtype="float16", max_tta_reconstruction_frames=125, edit_max_frames=500,
    )
    teacher_out = args.out / "teacher.jsonl"
    if args.resume_ar:
        existing = json.loads((args.out / "protocol.json").read_text(encoding="utf-8"))
        if existing != protocol:
            raise ValueError("Existing AR records were generated with different inputs or parameters")
        check_generated(args.out / "tta", tta)
        check_generated(args.out / "edit", edit)
        if teacher_out.is_file():
            if teacher_out.stat().st_size:
                raise ValueError("Existing nonempty teacher records require separate verification")
            teacher_out.rename(args.out / "teacher.first_attempt.jsonl")
        print("Reused verified Edit and T2A AR records", flush=True)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    frame = model.generate_frame
    with torch.inference_mode():
        if not args.resume_ar:
            edit_out = args.out / "edit/ar"
            edit_out.mkdir(parents=True)
            edit_args = SimpleNamespace(upstream=args.upstream, out=edit_out, source_tokens=args.source_tokens)
            write(edit_out / "results.jsonl", generate_edit(edit_args, edit, model, cfg))
            model.generate_frame = frame
            tta_out = args.out / "tta/ar"
            tta_out.mkdir(parents=True)
            tta_args = SimpleNamespace(upstream=args.upstream, out=tta_out)
            write(tta_out / "results.jsonl", generate_tta(tta_args, tta, model, cfg, tokenizer, prompt))
            model.generate_frame = frame
        write(teacher_out, teacher(args, tta, model, cfg, torch.device("cuda:0"), tokenizer, packer, prompt))
    (args.out / "summary.json").write_text(json.dumps(dict(
        tta=len(tta), edit=len(edit), peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(), wall_seconds=time.perf_counter()-start,
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("upstream", "weights", "generation", "tta", "edit", "source-tokens", "codec-cache", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--arm", choices=("reca", "t2a", "mix", "restore_reconstruction", "restore_both",
                                          "t2a_restore_aux", "t2a_restore_reason", "t2a_restore_reconstruction"), required=True)
    parser.add_argument("--resume-ar", action="store_true", help="Verify and reuse complete AR records before teacher replay")
    run(parser.parse_args())

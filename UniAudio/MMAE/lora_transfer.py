"""Reuse a frozen MMAE cohort and compare matched LoRA edit outputs with Base."""

import argparse
import json
from pathlib import Path
import shutil

from paired_metrics import check_coverage, index, paired_summary
from run_base_stage import file_sha, jsonl, key, write_json


ARMS = ("reca", "t2a", "mix")
METRICS = dict(IFR="instruction_following", CR="consistency", EMR="exact_match")
META_SHA = "41ea871b6f442bfc1a2bbd453980af107bf5027646d7fca1e93eac64a248b31b"
ADAPTERS = {
    "reca": "6fcc5b2c03c661614904106423f8df22e3b2fc2a550aef4da388695b1b9f950b",
    "t2a": "28df40b42c231b602d236182c8256981077b42c2d965fbea365ecda60a1bf6e2",
    "mix": "871fdcd94d58b67808a23b7319118c3c1390408f065e73bda3f8ddc8a054ba40",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False)+"\n")


def prepare(args):
    meta = args.previous/"data/judge_meta.json"
    manifest = args.previous/"data/editor.jsonl"
    selection = read(args.previous/"data/selection.json")
    if file_sha(meta) != META_SHA or file_sha(manifest) != selection["files"]["editor.jsonl"]:
        raise ValueError("Frozen MMAE inputs changed")
    rows = jsonl(manifest)
    if len(rows) != 20 or len({row["audio_sha256"] for row in rows}) != 20:
        raise ValueError("Expected the original 20 unique sound sources")
    base = index(read(args.previous/"predictions/source_instruction_media.json"), "Base media")
    check_coverage(index(rows,"editor"), base, "Base media")
    receipt = {}
    for row in rows:
        stem = key(row["id"])
        wav = args.scratch/"dataset/wav"/row["id"]/"audio1.wav"
        base_wav = args.scratch/"score_audio/source_instruction"/f"{stem}.wav"
        if file_sha(wav) != row["audio_sha256"] or file_sha(base_wav) != base[row["id"]]["output_sha256"]:
            raise ValueError(f"Unexpected restored media for {stem}")
        row["audio"] = str(wav)
        receipt[stem] = {kind:file_sha(args.scratch/"source_codec/tokens"/f"{stem}_{kind}.pt")
                         for kind in ("reason","semantic")}
    for arm, expected in ADAPTERS.items():
        if file_sha(args.weights/arm/"after2048.pt") != expected:
            raise ValueError(f"Unexpected adapter provenance for {arm}")
    out = args.run/"data"
    out.mkdir(exist_ok=False)
    write_jsonl(out/"editor.jsonl", rows)
    shutil.copyfile(meta, out/"judge_meta.json")
    write_jsonl(out/"shard_0.jsonl",rows[:3])
    for shard in range(1, 4):
        write_jsonl(out/f"shard_{shard}.jsonl",rows[3:][shard-1::3])
    write_json(out/"input_receipt.json",dict(previous_dir=str(args.previous),rows=len(rows),metadata_sha256=META_SHA,
                                               previous_manifest=file_sha(manifest),source_tokens=receipt,
                                               adapters=ADAPTERS,base_reuse="identical scored WAV bytes and Rubrics"))


def verify_predictions(args):
    manifest = index(jsonl(args.run/"data/editor.jsonl"),"editor")
    base = index(read(args.previous/"predictions/source_instruction_media.json"),"Base")
    coverage = {}
    for arm in ARMS:
        rows = index(read(args.run/"predictions"/f"{arm}_media.json"),arm)
        check_coverage(manifest,rows,arm)
        matched = 0
        for sample_id,row in rows.items():
            prev, new = base[sample_id]["editor"], row["editor"]
            if prev["seed"] != new["seed"]:
                raise ValueError(f"Unmatched generation seed {arm}/{sample_id}")
            if row["status"] != "ok":
                continue
            for field in ("prefix_sha256","audio_prefix_frames","prefix_frames","reconstruction_frame_cap"):
                if prev[field] != new[field]:
                    raise ValueError(f"Generation protocol changed {arm}/{sample_id}/{field}")
            matched += 1
        coverage[arm] = dict(total=len(rows),received_audio=matched,failed_ids=[k for k,v in rows.items() if v["status"]!="ok"])
    write_json(args.run/"editor_coverage.json",coverage)


def report(args):
    manifest = jsonl(args.run/"data/editor.jsonl")
    ids = index(manifest,"editor")
    old = read(args.previous/"judge_20/summary.json")
    new = read(args.run/"judge/summary.json")
    for field in ("metadata_sha256","judge_seed","batch","concurrency","temperature","top_k_disabled","top_p","max_new_tokens","max_rubric_attempts"):
        if old["config"][field] != new["config"][field]:
            raise ValueError(f"Judge protocol drift: {field}")
    for field in ("checkpoint_hashfile","dtype","checkpoint_revision","backend","tokenizer_padding_side"):
        if old["judge"][field] != new["judge"][field]:
            raise ValueError(f"Judge asset/runtime mismatch: {field}")

    by_arm = {"base":args.previous/"judge_20/source_instruction", "copy":args.previous/"judge_20/copy",
              **{arm:args.run/"judge"/arm for arm in args.arms}}
    samples, exclusions, results = {}, {}, {}
    for arm,folder in by_arm.items():
        per_sample = index([dict(row,id=row["sample_id"]) for row in read(folder/"per_sample.json")],arm)
        check_coverage(ids,per_sample,arm)
        raw = jsonl(folder/"results.jsonl")
        if len(raw) != 162 or len({(v['sample_id'],v['rubric_id']) for v in raw}) != 162:
            raise ValueError(f"Unexpected Rubric coverage for {arm}")
        exclusions[arm] = {row["sample_id"] for row in raw if len(row["scores"]) < 3}
        samples[arm] = per_sample
        results[arm] = dict(read(folder/"taxonomy.json")["overall"],
                            valid_audio=sum(v["has_prediction"] for v in per_sample.values()),
                            valid_votes=sum(len(v["scores"]) for v in raw),
                            incomplete_ids=sorted(exclusions[arm]))
    paired = {}
    contrasts = [("base", arm) for arm in args.arms]
    contrasts.extend((before, after) for before, after in (
        ("t2a", "mix"), ("restore_reconstruction", "restore_both"), ("t2a", "t2a_restore_aux")
    ) if before in args.arms and after in args.arms)
    for before,after in contrasts:
        cohort = [r for r in manifest if r["id"] not in exclusions[before] | exclusions[after]]
        by_metric = {}
        for label,field in METRICS.items():
            same = [r for r in cohort if all(samples[arm][r["id"]][field] is not None for arm in (before,after))]
            by_metric[label] = (paired_summary(same, [samples[before][r["id"]] for r in same],
                                               [samples[after][r["id"]] for r in same],field) if same else None)
        paired[f"{after}_minus_{before}"] = by_metric
    write_json(args.run/"edit_results.json",dict(official=results,paired=paired,expected=len(manifest),
               historical_base=True,judge_visible_devices=new["judge"]["visible_devices"],transport_errors=new["transport_errors"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","verify","report"))
    for name in ("previous","scratch","run","weights"):
        p.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--arms", nargs="+", default=ARMS)
    args = p.parse_args()
    {"prepare":prepare,"verify":verify_predictions,"report":report}[args.stage](args)

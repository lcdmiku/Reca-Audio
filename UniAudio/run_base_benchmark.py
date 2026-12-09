"""Select a UniAudio checkpoint on the frozen dev set, then run the local test baseline."""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from paired_metrics import check_coverage, index, paired_summary
from prepare_base_data import file_sha, jsonl
from run_base_stage import key, prepare_qa_options, write_json


REVISION = "dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c"
EP2_SHA = "a8c96ddb3acbd3249895169ef7876ae536813580c74b46f1cab122963f0525a2"
PROMPTS = dict(TTA="text-to-audio generation", TTM="text-to-music generation",
               audio_caption="audio caption", music_caption="music caption",
               audio_understanding="listen the audio. then answer the user's question")
SELECTION_METRICS = ("tta_clap", "ttm_clap", "qa_accuracy")


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def checked_slice(path, audit, expected):
    record = audit["manifests"][path.stem]
    if record["rows"] != expected or file_sha(path) != record["sha256"]:
        raise ValueError(f"Frozen manifest changed: {path}")
    rows = jsonl(path)
    if len(index(rows, str(path))) != expected:
        raise ValueError(f"Unexpected manifest size: {path}")
    return rows


def choose_base(scores):
    ep2, ep3 = scores["ep2"], scores["ep3"]
    votes = sum((ep3[m] > ep2[m]) - (ep3[m] < ep2[m]) for m in SELECTION_METRICS)
    if votes:
        return "ep3" if votes > 0 else "ep2"
    return "ep2" if ep2["cid_er"] > ep3["cid_er"] else "ep3"


def merge(manifest, output, shards):
    expected = index(jsonl(manifest), "manifest")
    records = index([row for shard in shards if shard.is_file() for row in jsonl(shard)], "worker output")
    failures = [row for row in records.values() if row["status"] != "ok"]
    missing, extra = sorted(expected.keys()-records.keys()), sorted(records.keys()-expected.keys())
    output.mkdir()
    write_rows(output / "results.jsonl", (records[key] for key in expected if key in records))
    write_json(output / "coverage.json", dict(expected=len(expected), actual=len(records), failed=len(failures),
               failed_rows=failures, missing_ids=missing, extra_ids=extra, manifest_sha256=file_sha(manifest)))
    check_coverage(expected, records, str(output))
    if failures:
        raise ValueError(f"{len(failures)} failed items in {output}")
    first = next(iter(records.values()))
    if "accuracy" in first:
        items = [{"id": item, "accuracy": records[item]["accuracy"], "prediction": records[item]["prediction"]}
                 for item in expected]
        write_json(output / "accuracy.json", dict(rows=len(items), correct=sum(r["accuracy"] for r in items),
                                                  accuracy=fmean(r["accuracy"] for r in items), per_item=items))


def wait_ep2(root, scratch):
    checksum = scratch / "weight.verified"
    pid = int((root / "ep2_download.pid").read_text())
    for _ in range(240):
        if checksum.is_file() and (scratch / "llm_ep2.checkpoint").is_file():
            if checksum.read_text().strip() != f"{EP2_SHA}  llm_ep2.checkpoint":
                raise ValueError("Unexpected ep2 verified digest")
            return
        proc = Path(f"/proc/{pid}/stat")
        if not proc.exists() or proc.read_text().split(")", 1)[1].split()[0] == "Z":
            raise RuntimeError(f"ep2 download ended without verification. See {root / 'ep2_download.log'}")
        time.sleep(10)
    raise TimeoutError("Timed out waiting for the pinned ep2 archive")


@dataclass(frozen=True)
class Job:
    name: str
    command: tuple
    after: tuple
    gpu: bool
    env: dict
    inspect_failed_shards: bool = False


class Plan:
    def __init__(self, args, source, workspace, scratch, weights):
        self.args = args
        self.source = source
        self.workspace = workspace
        self.scratch = scratch
        self.weights = weights
        self.jobs = {}

    def add(self, name, script, arguments, *, after=(), gpu=True, env=None, inspect_failed_shards=False):
        if name in self.jobs:
            raise ValueError(f"Duplicate job {name}")
        command = tuple(map(str, (sys.executable, self.source / script, *arguments)))
        self.jobs[name] = Job(name, command, tuple(after), gpu, env or {}, inspect_failed_shards)
        return name

    def stage(self, name, stage, task, manifest, out, *, checkpoint="ep3", after=(), tokens=None, steps=None):
        command = [stage, "--task", task, "--manifest", manifest, "--out", out, "--upstream", self.args.upstream,
                   "--weights", self.weights, "--checkpoint", f"llm_{checkpoint}.checkpoint"]
        if stage == "infer":
            command += ["--ar-only-imports", "--prompt", PROMPTS[task]]
            if checkpoint == "ep2":
                after = (*after, "dev.ep2.asset")
        else:
            command.append("--legacy-fairseq")
        if tokens:
            command += ["--input-tokens", tokens]
        if steps:
            command += ["--codec-steps", steps]
        return self.add(name, "run_base_stage.py", command, after=after)

    def inputs(self, name, rows, shards, text_only=False):
        folder = self.workspace / "manifests" / name
        folder.mkdir(parents=True)
        write_rows(folder / "full.jsonl", rows)
        payload = [{k: row[k] for k in ("id", "caption")} for row in rows] if text_only else rows
        result = []
        for i in range(min(shards, len(rows))):
            path = folder / f"shard_{i:02d}.jsonl"
            write_rows(path, payload[i::min(shards, len(rows))])
            result.append(path)
        return folder / "full.jsonl", result

    def merged(self, name, manifest, roots, outputs, depends):
        merge_job = self.add(name, "run_base_benchmark.py",
                             ["merge", manifest, outputs, *(root / "results.jsonl" for root in roots)],
                             after=depends, gpu=False, inspect_failed_shards=True)
        return merge_job, outputs / "results.jsonl"

    def generation(self, split, checkpoint, short, task, rows, shards, *, quality):
        label = f"{split}.{checkpoint}.{short}"
        folder = self.workspace / split / checkpoint / short
        folder.mkdir(parents=True)
        manifest, inputs = self.inputs(label, rows, shards, text_only=True)
        decoded, nodes = [], []
        steps = 25 if task == "TTA" else 10
        for i, shard in enumerate(inputs):
            token_dir, audio_dir = folder / f"tokens_{i:02d}", folder / f"audio_{i:02d}"
            gen = self.stage(f"{label}.ar{i:02d}", "infer", task, shard, token_dir, checkpoint=checkpoint)
            node = self.stage(f"{label}.decode{i:02d}", "decode", task, shard, audio_dir,
                              after=(gen,), tokens=token_dir / "tokens", steps=steps)
            decoded.append(audio_dir)
            nodes.append(node)
        merged, results = self.merged(f"{label}.merge", manifest, decoded, folder / "merged", nodes)
        common = ["--repo", self.args.upstream.parents[1], "--manifest", manifest, "--results", results,
                  "--scratch-dir", self.scratch]
        clap = Path.home() / ".cache/laion_clap/630k-audioset-best.pt"
        self.add(f"{label}.clap", "score_generation.py", [*common, "--out", folder/"clap.json",
                 "--clap-checkpoint", clap], after=(merged,))
        if quality:
            scorer = self.args.uniaudio / "scorers"
            self.add(f"{label}.kl", "score_generation.py", [*common, "--out", folder/"passt_kl.json",
                     "--stability-repo", scorer/"stable-audio-metrics"], after=(merged,),
                     env={"PYTHONPATH": os.pathsep.join(map(str, (scorer/"passt_deps", scorer/"passt")))})
            backend = "cnn14" if task == "TTA" else "vggish"
            self.add(f"{label}.{backend}", "score_generation.py", [*common, "--out", folder/f"{backend}.json",
                     "--frechet-backend", backend, "--device", "cuda"], after=(merged,))

    def understanding(self, split, checkpoint, short, task, rows, shards, *, cached=None, encode_key=None):
        label = f"{split}.{checkpoint}.{short}"
        folder = self.workspace / split / checkpoint / short
        folder.mkdir(parents=True)
        manifest, inputs = self.inputs(label, rows, shards)
        outputs, nodes = [], []
        for i, shard in enumerate(inputs):
            dependencies = ()
            if cached:
                tokens = cached
            elif encode_key:
                dependency, tokens = encode_key[i]
                dependencies = (dependency,)
            else:
                cache = folder / f"encode_{i:02d}"
                dependency = self.stage(f"{label}.encode{i:02d}", "encode", task, shard, cache)
                tokens, dependencies = cache / "tokens", (dependency,)
            target = folder / f"predict_{i:02d}"
            node = self.stage(f"{label}.infer{i:02d}", "infer", task, shard, target, checkpoint=checkpoint,
                              after=dependencies, tokens=tokens)
            outputs.append(target)
            nodes.append(node)
        merged, results = self.merged(f"{label}.merge", manifest, outputs, folder/"merged", nodes)
        if task == "audio_caption":
            java = self.args.uniaudio / "scorers/jdk/jdk4py/java-runtime/bin"
            self.add(f"{label}.cider", "score_caption.py", ["--manifest", manifest, "--results", results,
                     "--out", folder/"cider.json"], gpu=False, after=(merged,),
                     env={"PATH": os.pathsep.join((str(java), os.environ["PATH"]))})

    def reconstruction(self, short, rows, steps):
        folder = self.workspace / "test" / "codec" / short
        folder.mkdir(parents=True)
        label = f"test.codec.{short}"
        manifest, inputs = self.inputs(label, rows, 4)
        outputs, nodes = [], []
        for i, shard in enumerate(inputs):
            cache, audio = folder/f"encode_{i:02d}", folder/f"audio_{i:02d}"
            encoder = self.stage(f"{label}.encode{i:02d}", "encode", "reconstruction", shard, cache)
            decoder = self.stage(f"{label}.decode{i:02d}", "decode", "reconstruction", shard, audio,
                                 after=(encoder,), tokens=cache/"tokens", steps=steps)
            outputs.append(audio)
            nodes.append(decoder)
        merged, results = self.merged(f"{label}.merge", manifest, outputs, folder/"merged", nodes)
        if short == "vctk":
            self.add(f"{label}.stoi", "score_codec.py", ["--manifest", manifest, "--results", results,
                     "--out", folder/"stoi.json"], after=(merged,), gpu=False)


def free_gpus():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()
    return [str(device) for device, memory, utilization in (map(int, row.split(",")) for row in rows)
            if memory < 64 and utilization < 20]


def schedule(plan, results, event_file, worker_limit):
    active = {}
    base_env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                    PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    logs = plan.workspace / "logs"
    logs.mkdir(exist_ok=True)

    def log(name, status, **fields):
        record = dict(job=name, status=status, unix_time=time.time(), **fields)
        event_file.write(json.dumps(record) + "\n")
        event_file.flush()
        print(name, status, fields, flush=True)

    while True:
        for name, (proc, device, stream) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            stream.close()
            results[name] = "ok" if code == 0 else "failed"
            log(name, results[name], exit_code=code, gpu=device)
            del active[name]
        pending = [job for name, job in plan.jobs.items() if name not in results and name not in active]
        if not pending and not active:
            return
        occupied = {gpu for _, gpu, _ in active.values() if gpu is not None}
        available = [gpu for gpu in free_gpus() if gpu not in occupied][:max(0, worker_limit-len(occupied))]
        cpu_slots = max(0, 4-sum(gpu is None for _, gpu, _ in active.values()))
        for job in pending:
            if any(parent not in results for parent in job.after):
                continue
            blocked = [parent for parent in job.after if results[parent] != "ok"]
            if blocked and not job.inspect_failed_shards:
                results[job.name] = "blocked"
                log(job.name, "blocked", dependencies=blocked)
                continue
            if (job.gpu and not available) or (not job.gpu and not cpu_slots):
                continue
            gpu = available.pop(0) if job.gpu else None
            if gpu is None:
                cpu_slots -= 1
            env = dict(base_env, **job.env, CUDA_VISIBLE_DEVICES=gpu if job.gpu else "")
            stream = (logs / f"{job.name}.log").open("x", encoding="utf-8")
            worker = subprocess.Popen(job.command, cwd=plan.args.uniaudio, env=env, stdout=stream, stderr=subprocess.STDOUT)
            active[job.name] = (worker, gpu, stream)
            log(job.name, "running", pid=worker.pid, gpu=gpu)
        time.sleep(3)


def cached_development(uniaudio, destination, rows, frozen_sha, codec_sha):
    original = uniaudio / "diagnostics/crossmodal_dev_v1/cache"
    if (original/"source.sha256").read_text().strip() != frozen_sha:
        raise ValueError("Existing cache did not use this frozen development manifest")
    expected = index(rows, "frozen development audio")
    present = {}
    for shard in sorted(original.glob("shard_*")):
        if not shard.is_dir():
            continue
        protocol = json.loads((shard/"protocol.json").read_text())
        source = Path(protocol["manifest"])
        if protocol["weight_sha256"] != codec_sha or file_sha(source) != protocol["manifest_sha256"]:
            raise ValueError(f"Unverified development cache {shard}")
        covered = index(jsonl(shard/"results.jsonl"), "cached output")
        source_rows = index(jsonl(source), "cached manifest")
        check_coverage(source_rows, covered, "cache")
        for item, row in source_rows.items():
            if item in present or item not in expected or covered[item]["status"] != "ok" or (
                    row["audio_sha256"] != expected[item]["audio_sha256"]):
                raise ValueError(f"Development cache row mismatch {item}")
            present[item] = shard/"tokens"
    check_coverage(expected, present, "development token cache")
    destination.mkdir()
    for item, directory in present.items():
        for stream in ("reason", "semantic"):
            name = f"{key(item)}_{stream}.pt"
            source = directory/name
            if not source.is_file():
                raise FileNotFoundError(source)
            (destination/name).symlink_to(source)


def load_payload(path, count):
    payload = json.loads(path.read_text())
    if payload["rows"] != count or len(index(payload["per_item"], str(path))) != count:
        raise ValueError(f"Incomplete metric: {path}")
    return payload


def development_selection(workspace, datasets, weights):
    scores, records = {}, {}
    for ckpt in ("ep2", "ep3"):
        folder = workspace/"development"/ckpt
        tta = load_payload(folder/"tta/clap.json", 100)
        ttm = load_payload(folder/"ttm/clap.json", 60)
        qa = load_payload(folder/"qa/merged/accuracy.json", 40)
        cider = load_payload(folder/"audio_caption/cider.json", 100)
        scores[ckpt] = dict(tta_clap=tta["means"]["clap_nonfusion"], ttm_clap=ttm["means"]["clap_nonfusion"],
                            qa_accuracy=qa["accuracy"], qa_correct=qa["correct"], cid_er=cider["cider"])
        records[ckpt] = {k: v["per_item"] for k, v in (("tta", tta), ("ttm", ttm), ("qa", qa), ("cider", cider))}
    comparisons = {name: paired_summary(datasets[domain], records["ep2"][name], records["ep3"][name], metric)
                   for name, domain, metric in (("tta", "sound", "clap_nonfusion"), ("ttm", "music", "clap_nonfusion"),
                                                ("qa", "qa", "accuracy"), ("cider", "sound", "cider"))}
    selected = choose_base(scores)
    checkpoint = f"llm_{selected}.checkpoint"
    digest = next(line.split()[0] for line in (weights/"sha256.log").read_text().splitlines() if line.endswith(checkpoint))
    write_json(workspace/"selection.json", dict(selected=selected, checkpoint=checkpoint, sha256=digest,
               rule="equal rank across TTA CLAP, TTM CLAP and QA Accuracy; break ties by Audio Caption CIDEr, then ep3",
               development=scores, paired_ep3_minus_ep2=comparisons))
    return selected


def prepare_weights(uniaudio, workspace, ep2_dir):
    published = uniaudio/"weights/29690cd_ep3"
    weights = workspace/"weights"
    weights.mkdir()
    for asset in published.iterdir():
        if asset.name != "sha256.log" and not asset.name.startswith("."):
            (weights/asset.name).symlink_to(asset)
    (weights/"llm_ep2.checkpoint").symlink_to(ep2_dir/"llm_ep2.checkpoint")
    (weights/"sha256.log").write_text((published/"sha256.log").read_text() + f"{EP2_SHA}  llm_ep2.checkpoint\n")
    return weights


def run(args):
    work, source = args.out, Path(__file__).resolve().parent
    data = args.uniaudio/"data/base_v1"
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Unexpected upstream revision {revision}")
    episode = Path((work/"ep2_scratch.path").read_text().strip()).resolve()
    if episode.parent != Path("/dev/shm") or not episode.name.startswith("uniaudio_base_ep2."):
        raise ValueError("Expected this run's ep2 scratch folder")
    scratch = episode/"scoring"
    scratch.mkdir()
    weights = prepare_weights(args.uniaudio, work, episode)
    audit = json.loads((data/"data_audit.json").read_text())
    frozen = checked_slice(data/"development.jsonl", audit, 200)
    dev = {domain: [row for row in frozen if row["domain"] == domain] for domain in ("sound", "music", "qa")}
    if [len(rows) for rows in dev.values()] != [100, 60, 40]:
        raise ValueError("Unexpected development split")
    for row in dev["qa"]:
        prepare_qa_options(row)
    cache = work/"development_tokens"
    codec_name = "ReasoningCodec.checkpoint"
    codec_sha = next(line.split()[0] for line in (weights/"sha256.log").read_text().splitlines() if line.endswith(codec_name))
    cached_development(args.uniaudio, cache, dev["sound"]+dev["music"], audit["manifests"]["development"]["sha256"], codec_sha)
    write_json(work/"protocol.json", dict(upstream_commit=revision, checkpoint_revision="29690cd7c4ca26050b8199a17a831f66a9376f54",
               frozen_audit_sha256=file_sha(data/"data_audit.json"), source_sha256={p.name:file_sha(p) for p in source.glob("*.py")},
               target_seconds=10, precision="float16", topk_generation=50, temperature=0.9, cfg=1.0,
               ode_steps=dict(sound=25, music=10, speech=10), max_gpus=args.max_gpus,
               pending_scorers=["OpenL3 FD", "MusicGen FAD and KL", "GPT caption relevance and fluency",
                                "Codec Table 1 metrics beyond STOI"]))
    plan = Plan(args, source, work, scratch, weights)
    plan.add("dev.ep2.asset", "run_base_benchmark.py", ["await-ep2", work, episode], gpu=False)
    qa_parts = []
    _, inputs = plan.inputs("development.qa_shared", dev["qa"], 2)
    (work/"shared").mkdir()
    for i, shard in enumerate(inputs):
        target = work/"shared"/f"qa_encode_{i}"
        name = plan.stage(f"dev.qa.encode{i}", "encode", "audio_understanding", shard, target)
        qa_parts.append((name, target/"tokens"))
    for ckpt in ("ep3", "ep2"):
        plan.generation("development", ckpt, "tta", "TTA", dev["sound"], 4, quality=False)
        plan.generation("development", ckpt, "ttm", "TTM", dev["music"], 3, quality=False)
        plan.understanding("development", ckpt, "qa", "audio_understanding", dev["qa"], 2, encode_key=qa_parts)
        plan.understanding("development", ckpt, "audio_caption", "audio_caption", dev["sound"], 2, cached=cache)
        plan.understanding("development", ckpt, "music_caption", "music_caption", dev["music"], 2, cached=cache)

    results = {}
    with (work/"events.jsonl").open("x", encoding="utf-8") as events:
        schedule(plan, results, events, args.max_gpus)
        selected = development_selection(work, dev, weights)
        print(f"Development finished, selected {selected}", flush=True)
        plan = Plan(args, source, work, scratch, weights)
        ac = checked_slice(data/"audiocaps_test.jsonl", audit, 883)
        mc = checked_slice(data/"musiccaps_test.jsonl", audit, 1000)
        qa = checked_slice(data/"mmau_test_mini.jsonl", audit, 1000)
        # Gate formal work on the completed selection and the same frozen prompt-only assets.
        for name, rows in (("audiocaps_test", ac), ("musiccaps_test", mc)):
            text = checked_slice(data/f"{name}_text_only.jsonl", audit, len(rows))
            if text != [{key: row[key] for key in ("id", "caption")} for row in rows]:
                raise ValueError(f"Text-only manifest differs for {name}")
        plan.generation("test", selected, "tta", "TTA", ac, args.max_gpus, quality=True)
        plan.generation("test", selected, "ttm", "TTM", mc, args.max_gpus, quality=True)
        plan.understanding("test", selected, "audio_caption", "audio_caption", ac, 4)
        plan.understanding("test", selected, "music_caption", "music_caption", mc, 4)
        plan.understanding("test", selected, "qa", "audio_understanding", qa, 4)
        for label, name, steps in (("vctk", "codec_vctk", 10), ("sound", "codec_audiocaps_validation", 25),
                                   ("music", "codec_musiccaps", 10)):
            plan.reconstruction(label, checked_slice(data/f"{name}.jsonl", audit, 200), steps)
        schedule(plan, results, events, args.max_gpus)
    failed = {k:v for k, v in results.items() if v != "ok"}
    write_json(work/"completion.json", dict(selected=selected, jobs=results, failed_or_blocked=failed,
               state="completed_available_metrics" if not failed else "partial",
               pending_scorers=json.loads((work/"protocol.json").read_text())["pending_scorers"]))
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    launch = command.add_parser("run")
    for field in ("uniaudio", "upstream", "out"):
        launch.add_argument(f"--{field}", type=lambda value: Path(value).resolve(), required=True)
    launch.add_argument("--max-gpus", type=int, default=8, choices=range(1, 9))
    merge_args = command.add_parser("merge")
    merge_args.add_argument("manifest", type=Path)
    merge_args.add_argument("output", type=Path)
    merge_args.add_argument("shards", type=Path, nargs="+")
    asset = command.add_parser("await-ep2")
    asset.add_argument("root", type=Path)
    asset.add_argument("scratch", type=Path)
    args = parser.parse_args()
    if args.command == "merge":
        merge(args.manifest, args.output, args.shards)
    elif args.command == "await-ep2":
        wait_ep2(args.root, args.scratch)
    else:
        sys.exit(run(args))

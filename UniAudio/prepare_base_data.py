"""Build auditable UniAudio manifests from the ReCA server's local assets."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


SEED = 260204683


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def choose(rows, count, purpose):
    def order(row):
        key = f"{SEED}:{purpose}:{row['id']}"
        return hashlib.sha256(key.encode()).hexdigest(), row["id"]

    return sorted(rows, key=order)[:count]


def overlap(left, right):
    return {
        key: sorted({row[key] for row in left if row.get(key)} & {row[key] for row in right if row.get(key)})
        for key in ("audio_sha256", "source_group")
    }


def source_video(row):
    group = row.get("source_group") or ""
    return group.split(":")[1] if group.startswith("youtube:") else None


def available_audio(path):
    return path.is_file() and path.stat().st_size > 0


def deduplicate(rows):
    selected, used_hashes, used_groups = [], set(), set()
    for row in choose(rows, len(rows), "representative"):
        digest = row["audio_sha256"]
        group = row["source_group"]
        duplicate = digest in used_hashes or group in used_groups
        used_hashes.add(digest)
        used_groups.add(group)
        if not duplicate:
            selected.append(row)
    return selected


def catalog_audiocaps(csv_path, refs, dataset):
    refs = refs.resolve()
    available, missing = [], []
    ids = set()
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for prompt in csv.DictReader(stream):
            item_id = prompt["audiocap_id"]
            if item_id in ids:
                raise ValueError(f"Duplicate AudioCaps ID: {item_id}")
            ids.add(item_id)
            path = refs / f"{item_id}.wav"
            if not available_audio(path):
                missing.append(item_id)
                continue
            group = f"youtube:{prompt['youtube_id']}:{int(float(prompt['start_time']))}"
            available.append(dict(id=item_id, dataset=dataset, caption=prompt["caption"],
                                  audio=str(path), audio_sha256=file_sha(path), source_group=group))
    return deduplicate(available), available, missing


def catalog_jsonl(manifest, repo, dataset, audio_dir=None):
    available, missing = [], []
    ids = set()
    for raw in jsonl(manifest):
        item_id = str(raw["id"])
        if item_id in ids:
            raise ValueError(f"Duplicate {dataset} ID: {item_id}")
        ids.add(item_id)
        if audio_dir is None:
            path = repo / raw["audio"]
            group = raw.get("source_group")
        else:
            path = audio_dir / f"{item_id}.wav"
            video, start = item_id.rsplit("_", 1)
            group = f"youtube:{video}:{int(float(start))}"
        if not available_audio(path):
            missing.append(item_id)
            continue
        row = dict(raw, id=item_id, dataset=dataset, audio=str(path), audio_sha256=file_sha(path), source_group=group)
        if "prompt" in row:
            row["caption"] = row.pop("prompt")
        available.append(row)
    return available, missing


def catalog_vctk(root):
    root = root.resolve() if root else None
    paths = sorted(root.glob("wav48_silence_trimmed/p*/*_mic2.flac")) if root else []
    rows = []
    for path in paths:
        if available_audio(path):
            item_id = path.stem.removesuffix("_mic2")
            text = root / "txt" / path.parent.name / f"{item_id}.txt"
            if text.is_file():
                rows.append(dict(id=item_id, dataset="vctk_092", audio=str(path), audio_sha256=file_sha(path),
                                 source_group=f"vctk:{item_id}", caption=text.read_text(encoding="utf-8").strip()))
    return rows


def write_manifest(out, name, rows):
    path = out / f"{name}.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "sha256": file_sha(path)}


def prepare(args):
    repo = args.repo.resolve()
    data = repo / "runs/Benchmark/_data"
    ac_csv = data / "audiocaps/official_train_scale_v1"
    ac, ac_candidates, ac_missing = catalog_audiocaps(ac_csv / "official_test.csv", data / "audiocaps/full2/ref", "audiocaps_test")
    music_dir = data / "musiccaps"
    music, music_missing = catalog_jsonl(music_dir / "prompts1000.jsonl", repo, "musiccaps", music_dir / "ref")
    qa, qa_missing = catalog_jsonl(repo / "runs/Benchmark/MMAU/items.jsonl", repo, "mmau_test_mini")
    val_refs = args.audiocaps_validation_ref or (data / "audiocaps/official_validation_ref")
    val, _, val_missing = catalog_audiocaps(ac_csv / "official_val.csv", val_refs, "audiocaps_validation")
    vctk = catalog_vctk(args.vctk_root)

    music_test = choose(deduplicate(music), 1000, "musiccaps_test")
    test_rows = ac_candidates + music_test + qa
    embargo_hashes = {row["audio_sha256"] for row in test_rows}
    embargo_groups = {row["source_group"] for row in test_rows if row.get("source_group")}
    embargo_videos = {video for row in test_rows if (video := source_video(row))}
    val_eligible = [row for row in val if row["audio_sha256"] not in embargo_hashes
                    and row["source_group"] not in embargo_groups and source_video(row) not in embargo_videos]
    val_codec = choose(val_eligible, 200, "codec_validation")
    vctk_codec = choose(deduplicate(vctk), 200, "codec_vctk")
    dev_candidates = []
    if args.development:
        dev_candidates, dev_missing = catalog_jsonl(args.development, repo, "development")
        if dev_missing:
            raise ValueError(f"Missing development audio: {dev_missing[:10]}")
        if any(not row.get("source_group") for row in dev_candidates):
            raise ValueError("Development rows require a stable source_group")
    # Use separate prefixes so dataset IDs cannot collide across development domains.
    dev_candidates.extend(dict(row, id=f"audiocaps:{row['id']}", domain="sound") for row in val_eligible)
    formal = test_rows + val_codec + vctk_codec
    formal_hashes = {row["audio_sha256"] for row in formal}
    formal_groups = {row["source_group"] for row in formal if row.get("source_group")}
    formal_videos = {video for row in formal if (video := source_video(row))}
    dev_eligible = deduplicate([row for row in dev_candidates if row["audio_sha256"] not in formal_hashes
                                and row["source_group"] not in formal_groups and source_video(row) not in formal_videos])
    dev = [row for domain, count in (("sound", 100), ("music", 60), ("qa", 40))
           for row in choose([r for r in dev_eligible if r["domain"] == domain], count, f"dev_{domain}")]

    sets = {
        "audiocaps_test": ac,
        "musiccaps_test": music_test,
        "mmau_test_mini": qa,
        "codec_vctk": vctk_codec,
        "codec_audiocaps_validation": val_codec,
        "codec_musiccaps": choose(music_test, 200, "codec_musiccaps"),
        "development": dev,
    }
    for name in tuple(sets):
        if name != "development":
            sets[f"smoke_{name}"] = choose(sets[name], 20, f"smoke_{name}")
    targets = dict(musiccaps_test=1000, mmau_test_mini=1000, codec_vctk=200,
                   codec_audiocaps_validation=200, codec_musiccaps=200, development=200)
    targets.update({name: 20 for name in sets if name.startswith("smoke_")})
    dev_overlap = overlap(dev, formal) if dev else None
    if dev_overlap is not None:
        dev_overlap["youtube_id"] = sorted({source_video(row) for row in dev} & formal_videos)
    training_path = ac_csv / "train_7070.jsonl"
    training_rows = jsonl(training_path) if training_path.is_file() else []
    training_hashes = {row[key] for row in training_rows for key in ("sha256", "source_sha256") if row.get(key)}
    training_videos = {str(row["youtube_id"]) for row in training_rows if row.get("youtube_id")}
    historical_overlap = None
    if training_rows:
        historical_overlap = {name: dict(audio_sha256=sorted({row["audio_sha256"] for row in rows} & training_hashes),
                                         youtube_id=sorted({source_video(row) for row in rows} & training_videos))
                              for name, rows in sets.items() if not name.startswith("smoke_")}
    audit = dict(seed=SEED, audio_hash="SHA256 actual source file bytes", validation_level="presence and nonempty",
                 audiocaps_coverage=dict(official_ids=len(ac_candidates) + len(ac_missing), available_ids=len(ac_candidates),
                                         unique_sources=len(ac), unique_content_hashes=len({r['audio_sha256'] for r in ac_candidates})),
                 musiccaps_coverage=dict(available_ids=len(music), unique_candidates=len(deduplicate(music))),
                 missing_ids=dict(audiocaps_test=ac_missing, musiccaps=music_missing, mmau=qa_missing,
                                  audiocaps_validation=val_missing),
                 dev_counts=dict(Counter(row["domain"] for row in dev)), dev_formal_overlap=dev_overlap,
                 historical_reca_train_overlap=historical_overlap,
                 historical_reca_train_manifest_sha256=file_sha(training_path) if training_rows else None,
                 uniaudio_pretraining_membership="unverified",
                 formal_shared_sources=dict(audiocaps_musiccaps=overlap(ac_candidates, music_test),
                                            mmau_other=overlap(qa, ac_candidates + music_test)),
                 deficits={name: {"expected": target, "available": len(sets[name])}
                           for name, target in targets.items() if len(sets[name]) != target})
    args.out.mkdir(parents=True, exist_ok=False)
    audit["manifests"] = {name: write_manifest(args.out, name, rows) for name, rows in sets.items() if rows}
    for name in ("audiocaps_test", "musiccaps_test", "smoke_audiocaps_test", "smoke_musiccaps_test"):
        if sets[name]:
            prompts = [{"id": row["id"], "caption": row["caption"]} for row in sets[name]]
            audit["manifests"][f"{name}_text_only"] = write_manifest(args.out, f"{name}_text_only", prompts)
    (args.out / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: audit[key] for key in ("audiocaps_coverage", "musiccaps_coverage", "dev_counts",
                                                 "dev_formal_overlap", "historical_reca_train_overlap",
                                                 "deficits", "manifests")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audiocaps-validation-ref", type=Path)
    parser.add_argument("--vctk-root", type=Path)
    parser.add_argument("--development", type=Path, help="Independent JSONL with id, domain, audio and source_group")
    prepare(parser.parse_args())

"""Export only the verified contiguous generation shards for native inference."""

import argparse
import json
import math
from pathlib import Path

import torch


def stitch_shards(shards, shapes):
    if not shards or any(shard.keys()!=shapes.keys() for shard in shards):
        raise ValueError("The rank-local parameter names differ from the native model")
    weights = {}
    for name,shape in shapes.items():
        fragments = [shard[name].reshape(-1) for shard in shards]
        if any(part.dtype!=torch.float32 for part in fragments) or sum(p.numel() for p in fragments)!=math.prod(shape):
            raise ValueError(f"Inconsistent FP32 shard coverage for {name}")
        weights[name] = torch.cat(fragments).reshape(shape)
    return weights


def export(args):
    from fsdp_checkpoint import checked_shard, file_digest
    from full_generation import TRAINABLE
    from run_base_stage import published_metadata_types

    commit = json.loads((args.shards/"COMMITTED.json").read_text(encoding="utf-8"))
    protocol = commit["protocol"]
    receipts = dict((name, sha) for sha,name in (line.split("  ",1) for line in (args.weights/"sha256.log").read_text().splitlines()))
    world = protocol["world_size"]
    expected_layout = "no_shard/use_orig_params/block_wrap" if world == 1 else "full_shard/use_orig_params/block_wrap"
    if (protocol["layout"]!=expected_layout or world not in (1, 4, 8)
            or receipts["llm_ep3.checkpoint"]!=protocol["base_sha256"]):
        raise ValueError("Unsupported FSDP layout or mismatched Base")
    with torch.serialization.safe_globals(published_metadata_types()):
        native = torch.load(args.weights/"llm_ep3.checkpoint", map_location="meta", mmap=True, weights_only=True)["model"]
    shapes = {name:tuple(tensor.shape) for key,tensor in native.items()
              if (name:=key.removeprefix("module.")).partition(".")[0] in TRAINABLE}
    if sum(map(math.prod,shapes.values())) != sum(protocol["trainable_counts"].values()):
        raise ValueError("Native generation scope size does not match the training receipt")
    batch_size = protocol.get("effective_batch", protocol["world_size"])
    shards = []
    for rank in range(protocol["world_size"]):
        path,update = checked_shard(args.shards,rank,protocol)
        payload = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
        if (payload["updates"]!=update or payload["cursor"]!=update*batch_size
                or payload["protocol"]!=dict(protocol,rank=rank)):
            raise ValueError(f"Unexpected optimizer cursor or scope on rank {rank}")
        shards.append(payload["weights"])
    weights = stitch_shards(shards,shapes)
    args.out.mkdir(exist_ok=False)
    target = args.out/"generation_fp32.pt"
    torch.save(dict(weights=weights,protocol=protocol,update=update),target)
    receipt = dict(update=update,exposure=update*batch_size,includes_trainable_counts=protocol["trainable_counts"],
                   source_commit_sha256=file_digest(args.shards/"COMMITTED.json"),bytes=target.stat().st_size,
                   export_sha256=file_digest(target),base_sha256=protocol["base_sha256"])
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt),flush=True)


def apply_export(model,path,base_sha):
    from full_generation import TRAINABLE

    payload = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    named = {name:param for name,param in model.named_parameters() if name.partition(".")[0] in TRAINABLE}
    if payload["weights"].keys()!=named.keys() or payload["protocol"]["base_sha256"]!=base_sha:
        raise ValueError("Generation export does not match this native Base checkpoint")
    with torch.no_grad():
        for name,param in named.items():
            value = payload["weights"][name]
            if value.shape!=param.shape or value.dtype!=torch.float32 or param.dtype!=torch.float32:
                raise ValueError(f"Invalid native weight {name}")
            param.copy_(value)
    return payload["update"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("shards","weights","out"):
        p.add_argument("--"+flag,type=lambda s:Path(s).resolve(),required=True)
    export(p.parse_args())

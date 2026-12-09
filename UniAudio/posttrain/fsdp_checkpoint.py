"""Small commit manifest for same-topology FSDP restart shards."""

import hashlib
import json


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked_shard(root, rank, protocol):
    committed = json.loads((root/"COMMITTED.json").read_text(encoding="utf-8"))
    digests = committed["digests"]
    if (committed["protocol"] != protocol or len(digests) != protocol["world_size"]
            or not 0 <= rank < protocol["world_size"] or committed["update"] < 1):
        raise ValueError("FSDP checkpoint has a different Base, data order, or sharding topology")
    shard = root/f"rank{rank:02d}.pt"
    if file_digest(shard) != digests[rank]:
        raise ValueError(f"FSDP checkpoint digest differs for rank {rank}")
    return shard, committed["update"]

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from UniAudio.posttrain.fsdp_checkpoint import checked_shard


class TestFSDPCheckpoint(unittest.TestCase):
    def test_requires_committed_topology_and_matching_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            protocol = {"world_size": 2, "base_sha256": "base", "layout": "full_shard"}
            with self.assertRaises(FileNotFoundError):
                checked_shard(root, 0, protocol)
            shards = [b"rank zero", b"rank one"]
            for rank, data in enumerate(shards):
                (root/f"rank{rank:02d}.pt").write_bytes(data)
            (root/"COMMITTED.json").write_text(json.dumps({"protocol": protocol, "update": 4,
                "digests": [hashlib.sha256(data).hexdigest() for data in shards]}))
            self.assertEqual(checked_shard(root,1,protocol), (root/"rank01.pt",4))
            with self.assertRaises(ValueError):
                checked_shard(root,1,dict(protocol,world_size=1))
            (root/"rank01.pt").write_bytes(b"wrong bytes")
            with self.assertRaises(ValueError):
                checked_shard(root,1,protocol)

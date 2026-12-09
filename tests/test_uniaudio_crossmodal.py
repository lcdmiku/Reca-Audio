import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniAudio"))

from crossmodal_diagnostics import CONDITIONS, jensen_shannon, pack
from report_crossmodal import retrieval


class UniAudioCrossmodalTest(unittest.TestCase):
    def test_conditions_preserve_teacher_forcing_and_relative_mask_budget(self):
        cfg = SimpleNamespace(reason_bos=4098, reason_eos=4099, semantic_bos=8195,
                              semantic_eos=8194, audio_reason_card=4110)
        row = dict(reason=torch.arange(64).reshape(8, 8), reconstruction=torch.arange(40).reshape(5, 8),
                   caption_tokens=torch.tensor([23, 24]), seed=7)
        prefix = torch.zeros(7, 9, dtype=torch.long)
        prefix[-3:-1, -1] = row["caption_tokens"]
        mask = torch.zeros_like(prefix, dtype=torch.bool)
        mask[:, -1] = True
        donors = {"caption_tokens": {"caption_tokens": torch.tensor([52, 53, 54])},
                  "reason": {"reason": torch.arange(48).reshape(6, 8) + 200}}
        packs = {name: pack(row, name, cfg, (prefix, mask), donors) for name in CONDITIONS}
        target, base_mask, first = packs["joint"]
        self.assertTrue(torch.equal(target[first:-1, :8], row["reconstruction"] + cfg.audio_reason_card))
        for name, (tokens, active, start) in packs.items():
            self.assertTrue(torch.equal(tokens[start-1:], target[first-1:]))
            self.assertTrue(torch.equal(active[start-1:], base_mask[first-1:]))
            if name != "registered_reason":
                self.assertEqual(start, first)
        self.assertEqual(base_mask.sum().item() - packs["local_mask"][1].sum().item(), 16)
        self.assertEqual(packs["local_mask"][1].sum().item(), packs["spread_mask"][1].sum().item())
        self.assertFalse(torch.equal(packs["local_mask"][1], packs["spread_mask"][1]))

    def test_js_zero_for_same_distribution_and_nonzero_for_shift(self):
        p = torch.tensor([0.1, 0.2, 0.7]).log()
        q = torch.tensor([0.7, 0.2, 0.1]).log()
        self.assertAlmostEqual(float(jensen_shannon(p, p)), 0)
        self.assertAlmostEqual(float(jensen_shannon(p, q)), float(jensen_shannon(q, p)))
        self.assertGreater(float(jensen_shannon(p, q)), 0.2)

    def test_centered_bidirectional_retrieval_has_correct_pair_ranks(self):
        a = np.eye(4, dtype=np.float32)
        b = a + 4
        result, aligned, negative, ranks = retrieval(a, b, centered=True)
        np.testing.assert_allclose(aligned, np.ones(4))
        np.testing.assert_allclose(negative, np.full(4, -1/3), atol=np.finfo(np.float32).eps)
        np.testing.assert_array_equal(ranks[0], np.ones(4))
        self.assertEqual(result["reverse"]["mrr"], 1)

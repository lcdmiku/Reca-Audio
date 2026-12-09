import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from UniAudio.posttrain.ar_training import (
    audio_objective, pack_batch, restore_checkpoint, save_checkpoint,
)


def config():
    return SimpleNamespace(reason_bos=4098, reason_eos=4099, semantic_bos=8195,
                           semantic_eos=8194, audio_reason_card=4110)


class ARTrainingTests(unittest.TestCase):
    def test_routing_and_next_frame_supervision(self):
        prefix = torch.zeros(3, 9, dtype=torch.long)
        prefix[:, -1] = torch.tensor([21, 22, 23])
        route = prefix.bool()
        reason = torch.arange(16).reshape(2, 8)
        recon = torch.arange(8).reshape(1, 8)
        packed = pack_batch([(reason, recon, (prefix, route), "t2a"),
                             (reason, recon, None, "reca")], config())
        tokens, mask, stage = packed
        self.assertEqual(tokens.shape, (2, 10, 9))
        self.assertEqual(stage[0].tolist(), [0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
        self.assertEqual(stage[1].tolist(), [0, 0, 0, 0, 2, 2, 2, 0, 0, 0])
        self.assertEqual(tokens[0, 3, 0].item(), 4098)
        self.assertEqual(tokens[0, 7, 0].item(), 12305)
        self.assertEqual(tokens[0, 8, 0].item(), 4110)
        self.assertEqual(tokens[0, 9, 0].item(), 12304)
        self.assertTrue(mask[1, :7, :8].all())
        self.assertFalse(mask[1, 7:].any())

    def test_reca_prompt_routes_text_without_supervising_reasoning(self):
        prefix = torch.zeros(2, 9, dtype=torch.long)
        prefix[:, -1] = torch.tensor([21, 22])
        route = torch.zeros_like(prefix, dtype=torch.bool)
        route[:, -1] = True
        reason = torch.arange(16).reshape(2, 8)
        recon = torch.arange(8).reshape(1, 8)
        tokens, mask, stage = pack_batch([(reason, recon, (prefix, route), "reca"),
                                          (reason, recon, None, "reca")], config())
        torch.testing.assert_close(tokens[0, :2], prefix)
        torch.testing.assert_close(mask[0, :2], route)
        torch.testing.assert_close(tokens[0, 2:], tokens[1, :7])
        self.assertEqual(stage[0].tolist(), [0, 0, 0, 0, 0, 0, 2, 2, 2])
        self.assertEqual((stage[:, 1:] == 2).sum().item(), 6)
        self.assertFalse((stage == 1).any())

    def test_loss_all_eight_streams_with_masked_denominator(self):
        logits = torch.zeros(3, 8, 2, requires_grad=True)
        with torch.no_grad():
            logits[1, 7, 0] = 4.0
        labels = torch.zeros(3, 8, dtype=torch.long)
        labels[0] = -100
        labels[1, 7] = 1
        stages = torch.tensor([0, 1, 2])
        value, stats = audio_objective(logits, labels, stages)
        loss = torch.nn.functional.cross_entropy(logits[1:].reshape(-1, 2), labels[1:].reshape(-1))
        torch.testing.assert_close(value, loss)
        self.assertEqual(stats['reason_count'], 8)
        self.assertEqual(stats['reconstruction_count'], 8)
        value.backward()
        self.assertTrue((logits.grad[0] == 0).all())
        self.assertNotEqual(logits.grad[1, 7, 1].item(), 0)

    def test_resume_restores_optimizer_cursor_and_rng(self):
        parameter = nn.Parameter(torch.tensor([1.0]))
        named = {"projection.weight": parameter}
        optimizer = torch.optim.AdamW(named.values(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        def step():
            optimizer.zero_grad(set_to_none=True)
            (parameter * torch.rand(())).sum().backward()
            optimizer.step()

        step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"checkpoint.pt"
            save_checkpoint(path, named, optimizer, scaler, {"base": "test"}, 1, 1)
            step()
            expected = parameter.detach().clone()
            with self.assertRaises(ValueError):
                restore_checkpoint(path, named, optimizer, scaler, {"base": "wrong"})
            self.assertEqual(restore_checkpoint(path, named, optimizer, scaler, {"base": "test"}), (1, 1))
            step()
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()

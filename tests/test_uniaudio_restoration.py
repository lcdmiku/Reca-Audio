import unittest

import torch

from tests.test_uniaudio_ar_training import config
from UniAudio.posttrain.ar_training import audio_objective, pack_restoration


class RestorationPackingTests(unittest.TestCase):
    def test_share_exact_inputs_and_only_toggle_target_reason_loss(self):
        prefix = torch.tensor([[0]*8+[11], [0]*8+[12]])
        source = (torch.arange(16).reshape(2, 8), torch.arange(24, 32).reshape(1, 8))
        target = (torch.arange(32, 48).reshape(2, 8), torch.arange(48, 56).reshape(1, 8))
        prompt = prefix, prefix.bool()
        tokens, route, recon_only = pack_restoration(source, target, prompt, config(), supervise_reason=False)
        both_tokens, both_route, both = pack_restoration(source, target, prompt, config(), supervise_reason=True)
        torch.testing.assert_close(tokens, both_tokens)
        torch.testing.assert_close(route, both_route)
        self.assertEqual(tokens[0, 8, 0].item(), config().semantic_eos + config().audio_reason_card)
        self.assertEqual(tokens[0, 9, 0].item(), config().reason_bos)
        self.assertEqual(tokens[0, 12, 0].item(), config().reason_eos)
        self.assertTrue(route[0, 2:, :8].all())
        self.assertFalse(route[0, 2:, -1].any())
        self.assertEqual(recon_only.tolist(), [[0]*13+[2]*3])
        self.assertEqual(both.tolist(), [[0]*9+[1]*4+[2]*3])

    def test_enabling_reasoning_preserves_the_reconstruction_loss_coefficient(self):
        torch.manual_seed(8)
        logits = torch.randn(4, 8, 3, requires_grad=True)
        labels = torch.zeros(4, 8, dtype=torch.long)
        weights = torch.tensor([1 / 8, 1 / 16])
        single, _ = audio_objective(logits, labels, torch.tensor([0, 0, 2, 2]), weights)
        both, _ = audio_objective(logits, labels, torch.tensor([0, 1, 2, 2]), weights)
        grads_single, = torch.autograd.grad(single, logits, retain_graph=True)
        grads_both, = torch.autograd.grad(both, logits)
        torch.testing.assert_close(grads_single[2:], grads_both[2:], rtol=0, atol=0)
        self.assertFalse(grads_both[0].any())
        self.assertTrue(grads_both[1].any())

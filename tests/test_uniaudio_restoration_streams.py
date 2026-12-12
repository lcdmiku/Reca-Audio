import unittest

import torch

from test_uniaudio_ar_training import config
from UniAudio.posttrain.ar_training import pack_restoration, pack_stream_restoration
from UniAudio.posttrain.restoration_streams import causal_source_mask, task_gradient_metrics


class RestorationStreamsTests(unittest.TestCase):
    def test_only_source_payload_is_occluded(self):
        cfg = config()
        text = torch.tensor([[0] * 8 + [7], [0] * 8 + [8]])
        prompt = text, text.bool()
        source = (torch.full((2, 8), 3), torch.full((3, 8), 5))
        target = (torch.full((3, 8), 6), torch.full((4, 8), 7))
        base = pack_restoration(source, target, prompt, cfg, supervise_reason=True)
        for stream, hidden in (("reason", [7, 8, 9]), ("reconstruction", [3, 4])):
            modified, keep = pack_stream_restoration(source, target, prompt, cfg, stream)
            self.assertEqual(torch.where(~keep[0])[0].tolist(), hidden)
            self.assertEqual(base[0].shape, modified[0].shape)
            torch.testing.assert_close(base[0][keep], modified[0][keep])
            torch.testing.assert_close(base[1], modified[1])
            torch.testing.assert_close(base[2], modified[2])
            self.assertFalse(modified[2][~keep].any())
            zero = cfg.audio_reason_card if stream == "reason" else 0
            self.assertTrue(modified[0][~keep][..., :8].eq(zero).all())

    def test_attention_mask_does_not_transmit_hidden_keys_or_future(self):
        keep = torch.tensor([[True, False, True, True]])
        mask = causal_source_mask(keep, torch.float32)
        expected = torch.tensor([[True, False, False, False], [True, False, False, False],
                                 [True, False, True, False], [True, False, True, True]])
        self.assertEqual(mask.shape, (1, 1, 4, 4))
        self.assertTrue(torch.equal(mask[0, 0].isfinite(), expected))

    def test_gradient_accounting_keeps_auxiliary_weight_explicit(self):
        metric = task_gradient_metrics(4.0, 1.0, -1.0, 0.1)
        self.assertAlmostEqual(metric["tta_norm"], 2.0)
        self.assertAlmostEqual(metric["restore_norm"], 10.0)
        self.assertAlmostEqual(metric["weighted_restore_norm"], 1.0)
        self.assertAlmostEqual(metric["cosine"], -0.5)
        self.assertAlmostEqual(metric["weighted_norm_ratio"], 0.5)

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs/Benchmark/AudioEdit"))

from token_pool import center_time_samples, median_rms_alignment, pool_diagnostics, token_rms, uniform_time_pool


class TokenPoolTest(unittest.TestCase):
    def test_center_sampling_returns_only_unmodified_original_positions(self):
        tokens = torch.arange(750, dtype=torch.float32).reshape(250, 3)
        sampled = center_time_samples(tokens, 50)
        self.assertTrue(torch.equal(sampled, tokens[2:248:5]))
        self.assertFalse(torch.equal(center_time_samples(tokens.square(), 50),
                                     uniform_time_pool(tokens.square(), 50)))
        with self.assertRaises(ValueError):
            center_time_samples(tokens, 49)

    def test_global_calibration_matches_token_median_and_preserves_direction(self):
        # Neither row in isolation calls for the common cohort-level factor.
        reference = torch.tensor([[[1., 0.], [1., 0.]], [[3., 0.], [3., 0.]]])
        pooled = torch.tensor([[[0.25, 0.], [0.25, 0.]], [[1.75, 0.], [1.75, 0.]]])
        scale = median_rms_alignment(token_rms(reference.flatten(0, 1)), token_rms(pooled.flatten(0, 1)))
        self.assertAlmostEqual(scale, 2., places=6)
        restored = pooled * scale
        self.assertFalse(torch.equal(restored, reference))
        torch.testing.assert_close(restored / scale, pooled)
        for a, b in zip(pooled, restored, strict=True):
            torch.testing.assert_close(torch.nn.functional.cosine_similarity(a, b), torch.ones(2))
        with self.assertRaises(ValueError):
            median_rms_alignment(torch.ones(2), torch.zeros(2))

    def test_contiguous_uniform_groups_cover_first_to_last_token(self):
        timeline = torch.arange(250, dtype=torch.float32)
        tokens = torch.stack((timeline, 2 * timeline + 1000), dim=1)
        for count in (125, 50, 25):
            with self.subTest(count=count):
                width = 250 // count
                centers = torch.arange(count) * width + (width - 1) / 2
                expected = torch.stack((centers, 2 * centers + 1000), dim=1)
                torch.testing.assert_close(uniform_time_pool(tokens, count), expected)

    def test_identity_preserves_exact_input_and_dtype(self):
        tokens = torch.arange(8, dtype=torch.float16).reshape(4, 2)
        self.assertIs(uniform_time_pool(tokens, 4), tokens)
        self.assertEqual(uniform_time_pool(tokens, 2).dtype, torch.float16)

    def test_rejects_incomplete_time_groups(self):
        for count in (0, 3, 251):
            with self.subTest(count=count), self.assertRaises(ValueError):
                uniform_time_pool(torch.ones(250, 3), count)

    def test_group_average_diagnostics_capture_loss_without_normalization(self):
        tokens = torch.tensor([[1., -1.], [3., 1.], [2., 0.], [2., 0.]])
        pooled = uniform_time_pool(tokens, 2)
        evidence = pool_diagnostics(tokens, pooled)
        torch.testing.assert_close(pooled, torch.tensor([[2., 0.], [2., 0.]]))
        self.assertAlmostEqual(evidence["expanded_energy_retention"], 0.8)
        self.assertAlmostEqual(evidence["relative_reconstruction_l2"], (0.2 ** 0.5))
        self.assertAlmostEqual(evidence["before"]["l2"], 20 ** 0.5, places=6)
        self.assertAlmostEqual(evidence["after"]["l2"], 8 ** 0.5, places=6)
        self.assertAlmostEqual(evidence["before"]["rms"], 2.5 ** 0.5, places=6)
        self.assertAlmostEqual(evidence["after"]["rms"], 2 ** 0.5, places=6)

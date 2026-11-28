import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs/Benchmark/AudioEdit"))

from token_pool import pool_diagnostics, uniform_time_pool


class TokenPoolTest(unittest.TestCase):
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

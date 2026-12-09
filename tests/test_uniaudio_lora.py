import unittest
from unittest.mock import patch

import torch
from torch import nn

from UniAudio.posttrain.lora import LoRALinear, task_weights, learning_rate, load_inference_adapter


class TestLoRA(unittest.TestCase):
    def test_zero_update_and_frozen_weights(self):
        layer = nn.Linear(5, 7, bias=False)
        inputs = torch.randn(2, 4, 5)
        expected = layer(inputs).detach()
        lora = LoRALinear(layer, rank=2, alpha=4)
        torch.testing.assert_close(lora(inputs), expected, rtol=0, atol=0)
        lora(inputs).sum().backward()
        self.assertIsNone(layer.weight.grad)
        self.assertGreater(lora.up.weight.grad.norm().item(), 0)
        self.assertEqual(sum(p.numel() for p in lora.parameters() if p.requires_grad), 2*(5+7))

    def test_weights_balance_tasks_and_count_only_valid_tokens(self):
        self.assertEqual(task_weights(["reca", "t2a", "reca", "t2a"], [100, 60, 300, 60]),
                         [0.125, 0.25, 0.375, 0.25])
        self.assertEqual(task_weights(["reca"] * 4, [1, 1, 2, 4]), [0.125, 0.125, 0.25, 0.5])

    def test_learning_rate_uses_planned_window_index(self):
        self.assertAlmostEqual(learning_rate(0), 5e-5 / 26)
        self.assertAlmostEqual(learning_rate(25), 5e-5)
        self.assertAlmostEqual(learning_rate(511), 5e-6)
        self.assertLess(learning_rate(127), learning_rate(63))

    def test_inference_adapter_requires_the_expected_arm_and_base(self):
        state = dict(cursor=2048, updates=512, protocol=dict(arm="reca", base_sha256="base-sha"), weights={})
        with patch("torch.load", return_value=state):
            with self.assertRaises(ValueError):
                load_inference_adapter(nn.Module(), "adapter.pt", "mix", "base-sha")
            with self.assertRaises(ValueError):
                load_inference_adapter(nn.Module(), "adapter.pt", "reca", "different-base")

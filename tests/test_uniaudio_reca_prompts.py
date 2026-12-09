import unittest
from pathlib import Path

import torch

from UniAudio.posttrain.reca_prompts import ReCAPromptBank


class ReCAPromptTests(unittest.TestCase):
    def test_uses_audio_omni_bank_with_replayable_per_exposure_selection(self):
        bank_path = Path(__file__).resolve().parents[1] / "runs/scripts/const.py"
        encode = lambda prompt: torch.tensor(list(prompt.encode()) + [128001])
        bank = ReCAPromptBank(bank_path, encode)
        self.assertGreaterEqual(bank.protocol["count"], 100)
        order = [bank.sample(index, 42)[0] for index in range(64)]
        self.assertGreater(len(set(order)), 1)
        resumed = ReCAPromptBank(bank_path, encode)
        self.assertEqual(resumed.protocol, bank.protocol)
        self.assertEqual([resumed.sample(index, 42)[0] for index in range(32, 64)], order[32:])
        self.assertNotEqual([bank.sample(index, 43)[0] for index in range(64)], order)
        _, (tokens, mask) = resumed.sample(32, 42)
        self.assertEqual(tokens[-1, -1].item(), 128001)
        self.assertTrue(mask[:, -1].all())
        self.assertFalse(mask[:, :-1].any())
        self.assertFalse(tokens[:, :-1].any())

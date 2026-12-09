"""Replayable sampling from the Audio-Omni reconstruction prompt bank."""

import hashlib
import json
import random
import runpy
from types import SimpleNamespace

import torch


class ReCAPromptBank:
    def __init__(self, path, tokenize_prompt):
        prompts = runpy.run_path(str(path))["get_audio_recon_prompt_list"]()
        if len(prompts) < 2 or any(not isinstance(text, str) or not text.strip() for text in prompts):
            raise ValueError("Expected a diverse Audio-Omni reconstruction prompt bank")
        encoded = [tokenize_prompt(text) for text in prompts]
        self.prefixes = []
        for ids in encoded:
            tokens = ids.new_zeros((ids.numel(), 9))
            tokens[:, -1] = ids
            route = torch.zeros_like(tokens, dtype=torch.bool)
            route[:, -1] = True
            self.prefixes.append((tokens, route))
        self.protocol = {
            "count": len(prompts),
            "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            "token_sha256": hashlib.sha256(json.dumps([ids.tolist() for ids in encoded]).encode()).hexdigest(),
            "sampling": "reca-prompt-v1:seed:global_exposure_position",
        }

    def sample(self, position, seed):
        chooser = random.Random(f"reca-prompt-v1:{seed}:{position}")
        index = chooser.randrange(len(self.prefixes))
        return index, self.prefixes[index]


def native_prompt_bank(path, upstream, tokenizer=None):
    from multi_task_inference import _get_prompt_tensor
    from tools.tokenizer.Text2ID.text_tokenizer import TextTokenizer

    if tokenizer is None:
        tokenizer = TextTokenizer(checkpoint_dir=str(upstream / "tools/tokenizer/Text2ID/llama3_2_tokenizer"))

    def encode(text):
        flags = SimpleNamespace(prompt_text=text, prompt_json=None)
        return _get_prompt_tensor(flags, tokenizer, "reason_to_semantic")

    return ReCAPromptBank(path, encode)

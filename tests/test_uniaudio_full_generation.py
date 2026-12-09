import unittest

import torch
from torch import nn

from UniAudio.posttrain.full_generation import configure_scope, optimizer_groups


class FullGenerationScopeTests(unittest.TestCase):
    def test_only_four_generation_groups_have_grads_and_update(self):
        model = nn.Module()
        model.audio_generation_expert = nn.Linear(4, 4, bias=False)
        model.projection = nn.Linear(4, 4, bias=False)
        model.decoder = nn.Linear(4, 4, bias=False)
        model.audio_head = nn.Parameter(torch.rand(4, 4))
        model.audio_embeddings = nn.Embedding(6, 4)
        model.audio_understanding_expert = nn.Linear(4, 4)
        model.backbone = nn.Module()
        model.backbone.wte = nn.Embedding(6, 4)
        model.backbone.context = nn.Linear(4, 4)
        model.codec = nn.Linear(4, 4)
        train, frozen = configure_scope(model)
        self.assertEqual(set(train), {"audio_generation_expert", "projection", "decoder", "audio_head"})
        self.assertIn("backbone.wte.weight", frozen)
        self.assertIn("codec.weight", frozen)
        opt = torch.optim.AdamW(optimizer_groups(train), lr=.01, weight_decay=0)
        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        context = model.audio_embeddings(torch.tensor([1,2])) + model.backbone.wte(torch.tensor([1,2]))
        context = model.backbone.context(model.audio_understanding_expert(model.codec(context)))
        pred = model.decoder(model.projection(model.audio_generation_expert(context))) @ model.audio_head
        pred.square().mean().backward()
        opt.step()
        for group in train.values():
            for name,param in group.items():
                self.assertTrue(param.requires_grad)
                self.assertGreater(param.grad.abs().sum().item(),0)
                self.assertFalse(torch.equal(param,before[name]))
        for name,param in frozen.items():
            self.assertFalse(param.requires_grad)
            self.assertIsNone(param.grad)
            self.assertTrue(torch.equal(param,before[name]))

    def test_missing_native_module_fails_before_training(self):
        with self.assertRaises(ValueError):
            configure_scope(nn.Linear(4, 4))

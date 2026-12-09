import unittest

import torch

from UniAudio.posttrain.export_generation import stitch_shards


class TestGenerationExport(unittest.TestCase):
    def test_preserves_rank_order_and_original_tensor_shapes(self):
        shards = [{"p":torch.tensor([0.,1.,2.]),"q":torch.tensor([])},
                  {"p":torch.tensor([3.,4.,5.]),"q":torch.tensor([8.])},
                  {"p":torch.tensor([]),"q":torch.tensor([9.])}]
        recovered = stitch_shards(shards,{"p":(2,3),"q":(2,)})
        torch.testing.assert_close(recovered["p"],torch.arange(6,dtype=torch.float32).reshape(2,3))
        torch.testing.assert_close(recovered["q"],torch.tensor([8.,9.]))

    def test_rejects_missing_parameters_or_slice_data(self):
        with self.assertRaises(ValueError):
            stitch_shards([{"p":torch.zeros(1)},{"q":torch.zeros(1)}],{"p":(2,)})
        with self.assertRaises(ValueError):
            stitch_shards([{"p":torch.zeros(1)},{"p":torch.zeros(1)}],{"p":(3,)})

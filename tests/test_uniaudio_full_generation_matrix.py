import unittest

import torch

from UniAudio.posttrain.full_generation_matrix import (
    AUXILIARY_ARM, BATCH_SIZE, gradient_factor, objective_weights, rank_positions, task_for, window_tasks,
)


class FullGenerationMatrixTests(unittest.TestCase):
    def test_same_step_exposures_at_both_world_sizes(self):
        expected = [set(range(start, start + BATCH_SIZE)) for start in (0, 8, 16)]
        for world in (1, 4, 8):
            positions = [rank_positions(rank, world, 3) for rank in range(world)]
            for step, group in enumerate(zip(*positions, strict=True)):
                window = [position for rank in group for position in rank]
                self.assertEqual(len(window), BATCH_SIZE)
                self.assertEqual(set(window), expected[step])
                self.assertEqual([task_for("mix", i) for i in window].count("reca"), 4)

    def test_gradient_factor_compensates_fsdp_rank_averaging(self):
        counts = torch.tensor([1, 7, 5, 19])
        task = [0, 0, 1, 1]
        pool = torch.tensor([8, 24])
        for world in (1, 4, 8):
            factors = [gradient_factor(int(n), pool[t], world, 2) for n, t in zip(counts, task)]
            self.assertAlmostEqual(sum(factors[:2]).item() / world, 0.5)
            self.assertAlmostEqual(sum(factors[2:]).item() / world, 0.5)
        self.assertEqual(gradient_factor(8, pool[0], 4, 1).item(), 4)

    def test_auxiliary_reuses_each_native_t2a_sample(self):
        positions = range(2, 8, 4)
        main = window_tasks("t2a", positions)
        self.assertEqual(main, [("t2a", 2), ("t2a", 6)])
        self.assertEqual(window_tasks(AUXILIARY_ARM, positions), main + [("restore_both", 2), ("restore_both", 6)])

    def test_auxiliary_keeps_native_t2a_coefficient_and_adds_point_one_per_stage(self):
        global_tokens = torch.tensor([64, 128])
        a, a_stage = objective_weights("t2a", "t2a", 23, global_tokens, 4, 1)
        b, b_stage = objective_weights(AUXILIARY_ARM, "t2a", 23, global_tokens, 4, 2)
        torch.testing.assert_close(a, b)
        self.assertIsNone(a_stage)
        self.assertIsNone(b_stage)
        factor, stages = objective_weights(AUXILIARY_ARM, "restore_both", 23, global_tokens, 4, 2)
        self.assertEqual(factor, 1.0)
        torch.testing.assert_close(stages * global_tokens / 4, torch.full((2,), 0.1))

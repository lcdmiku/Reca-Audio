import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs/Benchmark/AudioEdit"))

from report_joint_weights import within_model_delta


class JointWeightTransferTest(unittest.TestCase):
    def test_within_model_delta_keeps_only_paired_metric_values(self):
        a0 = [dict(id="a", group="g", kind="add", joint_success=0, preserve_embeddings=.25, edit_success=None)]
        a1 = [dict(id="a", group="g", kind="add", joint_success=1, preserve_embeddings=.50, edit_success=1)]
        self.assertEqual(within_model_delta(a1, a0),
                         [dict(id="a", group="g", kind="add", joint_success=1, preserve_embeddings=.25)])

    def test_within_model_delta_rejects_mismatched_source_group(self):
        a0 = [dict(id="a", group="g1", kind="add")]
        a1 = [dict(id="a", group="g2", kind="add")]
        with self.assertRaises(ValueError):
            within_model_delta(a1, a0)

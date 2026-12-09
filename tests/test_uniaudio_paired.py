import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniAudio"))

from paired_metrics import paired_summary


class PairedUniAudioTest(unittest.TestCase):
    def setUp(self):
        self.manifest = [dict(id="a", source_group="audio_1"), dict(id="b", source_group="audio_1"), dict(id="c")]
        self.base = [dict(id="a", score=0), dict(id="b", score=1), dict(id="c", score=0)]
        self.candidate = [dict(id="c", score=1), dict(id="b", score=1), dict(id="a", score=1)]

    def test_pairs_by_id_and_preserves_audio_groups(self):
        result = paired_summary(self.manifest, self.base, self.candidate, "score", samples=100)
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["independent_groups"], 2)
        self.assertAlmostEqual(result["mean_delta"], 2 / 3)
        self.assertEqual([row["id"] for row in result["scores"]], ["a", "b", "c"])

    def test_fails_loudly_for_missing_and_nonfinite_scores(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            paired_summary(self.manifest, self.base, self.candidate[:-1], "score")
        self.candidate[0]["score"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            paired_summary(self.manifest, self.base, self.candidate, "score")

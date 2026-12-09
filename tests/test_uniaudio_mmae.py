import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniAudio" / "MMAE"))

from prepare_smoke import rank_sound, unpack, validate_editor


def item(sample_id, operation, modality="sound"):
    return dict(id=sample_id, modality=modality, complexity="single",
                operations=[dict(operation=operation)],
                messages=[dict(role="user", content=[dict(type="text", text="Change the sound"),
                    dict(type="audio", audio_url=f"wav/{sample_id}/audio1.wav")])])


class MMAEPreparationTest(unittest.TestCase):
    def test_editor_fields_reject_leaking_rubric(self):
        row = dict(id="1", instruction="Remove the engine", audio="/tmp/source.wav",
                   audio_sha256="a"*64, target_samples_24k=240000)
        validate_editor(row)
        with self.assertRaisesRegex(ValueError, "Unexpected field"):
            validate_editor(dict(row, rubrics=[{"question": "Target content"}]))

    def test_sound_selection_is_stratified_and_independent_of_rubrics(self):
        rows = [item("a", "addition"), item("b", "addition"), item("c", "removal"),
                item("d", "removal", modality="music")]
        actual = [(operation, row["id"]) for operation, row in rank_sound(rows, 7)]
        changed = [dict(row, rubrics=[{"question": "changed"}]) for row in reversed(rows)]
        self.assertEqual(actual, [(op, row["id"]) for op, row in rank_sound(changed, 7)])
        self.assertEqual([op for op, _ in actual], ["addition", "removal", "addition"])

    def test_unexpected_source_is_rejected(self):
        row = item("a", "addition")
        row["messages"][0]["content"][1]["audio_url"] = "../audio1.wav"
        with self.assertRaisesRegex(ValueError, "Unexpected source path"):
            unpack(row)

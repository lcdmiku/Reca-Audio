import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniAudio"))

from prepare_base_data import catalog_audiocaps, choose, overlap
from audit_mma_answer_format import exact_response
from run_base_benchmark import choose_base
from run_base_stage import check_manifest
import run_base_stage
import score_generation


class UniAudioBaseDataTest(unittest.TestCase):
    def test_audiocaps_dedup_uses_official_ids_and_actual_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for utterance, encoded in (("1", b"same"), ("2", b"same"), ("3", b"other"), ("9", b"extra")):
                (root / f"{utterance}.wav").write_bytes(encoded)
            csv = root / "test.csv"
            csv.write_text("audiocap_id,youtube_id,start_time,caption\n"
                           "1,video_a,0,First caption\n2,video_a,0,Second caption\n"
                           "3,video_b,0,Another audio\n4,video_c,0,Missing audio\n", encoding="utf-8")
            rows, available, missing = catalog_audiocaps(csv, root, "audiocaps_test")
            self.assertEqual((len(rows), len(available), missing), (2, 3, ["4"]))
            self.assertEqual({row["source_group"] for row in rows}, {"youtube:video_a:0", "youtube:video_b:0"})
            self.assertEqual(choose(rows, 1, "smoke"), choose(list(reversed(rows)), 1, "smoke"))

    def test_cross_split_overlap_detects_reencodes_with_known_source(self):
        dev = [{"source_group": "youtube:clip:0", "audio_sha256": "one"}]
        test = [{"source_group": "youtube:clip:0", "audio_sha256": "another"}]
        self.assertEqual(overlap(dev, test), {"audio_sha256": [], "source_group": ["youtube:clip:0"]})

    def test_text_generation_rejects_reference_fields(self):
        args = SimpleNamespace(stage="infer", task="TTA")
        check_manifest([dict(id="1", caption="Rain")], args)
        with self.assertRaisesRegex(ValueError, "only id and caption"):
            check_manifest([dict(id="1", caption="Rain", audio="reference.wav")], args)

    def test_semantic_frame_limit_preserves_bos_and_reasoning_frames(self):
        source = """def generate(frame_stream):
    pre_reason_token, pre_semantic_token = [], []
    for audio_tokens, is_reason in frame_stream:
            if is_reason:
                pre_reason_token.append(audio_tokens)
            else:
                    pre_semantic_token.append(audio_tokens[0:1,:]-self.audio_reason_card)
    return pre_reason_token[1:], torch.stack(pre_semantic_token[1:])"""

        class Frame:
            def __getitem__(self, _):
                return self

            def __sub__(self, _):
                return self

        namespace = {"self": SimpleNamespace(audio_reason_card=1), "torch": SimpleNamespace(stack=list)}
        patched = run_base_stage.limit_reconstruction_frames(source)
        exec(patched, namespace)
        reasoning, reconstruction = namespace["generate"]([(Frame(), True)] * 60 + [(Frame(), False)] * 160)
        self.assertEqual((len(reasoning), len(reconstruction)), (59, 125))

    def test_scoring_window_follows_short_reference_and_caps_long_reference(self):
        scoring_frames = score_generation.scoring_frames
        self.assertEqual(scoring_frames(16_000 * 8, 16_000), 192_000)
        self.assertEqual(scoring_frames(160_128, 16_000), 240_000)

    def test_clap_singleton_preserves_batch_dimension_and_one_output(self):
        def text_embedding(texts, *, use_tensor):
            self.assertFalse(use_tensor)
            self.assertGreater(len(texts), 1, "CLAP squeezes a singleton text batch")
            return [len(text) for text in texts]

        model = SimpleNamespace(get_text_embedding=text_embedding)
        embed = score_generation.embed_clap_text_batch
        self.assertEqual(embed(model, ["rain"]), [4])
        self.assertEqual(embed(model, ["rain", "wind gusts"]), [4, 10])

    def test_mmsu_nullable_choices_and_answer_use_same_option_labels(self):
        row = dict(id="mmsu:test", dataset="development", domain="qa",
                   choices=["female", "male", None, None], answer="female")
        self.assertEqual(run_base_stage.prepare_qa_options(row), (["(A) female", "(B) male"], "(A) female"))

    def test_mma_options_above_d_are_recognized_and_reasoning_text_is_not_reclassified(self):
        choices = ["(A) One", "(B) Two", "(C) Three", "(D) Four", "(E) Five"]
        self.assertEqual(run_base_stage.prepare_qa_options(dict(choices=choices, answer="(E) Five"))[0], choices)
        options = {"A": "One", "E": "Five"}
        self.assertEqual(exact_response("Answer: E", options), ("E", "label_only"))
        self.assertEqual(exact_response("I considered A and E.", options), (None, "other"))

    def test_base_selection_uses_equal_task_votes_then_cider(self):
        ep2 = dict(tta_clap=0.8, ttm_clap=0.2, qa_accuracy=0.1, cid_er=0.9)
        ep3 = dict(tta_clap=0.4, ttm_clap=0.3, qa_accuracy=0.2, cid_er=0.5)
        self.assertEqual(choose_base(dict(ep2=ep2, ep3=ep3)), "ep3")
        ep3["qa_accuracy"] = ep2["qa_accuracy"]
        self.assertEqual(choose_base(dict(ep2=ep2, ep3=ep3)), "ep2")

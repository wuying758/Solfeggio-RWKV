"""A scoring migration must rebuild conditions while preserving music and split."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rescore import rescore_row
from evaluate_grid import summarize
from solfege.generation.conditions import condition_prefix, encode_example, training_request
from solfege.notation.events import ABCEventTokenizer
from solfege.rules.score import STANDARD
from solfege.training.io import canonical, write
from solfege.training.joint_data.release import FORMAT, _read_bound
from solfege.training.joint_data.stream import JointStream
from solfege.training.core.schema import SegmentRef
from solfege.training.relabel import relabel_row, rebuild_joint

ABC = "M:4/4\nL:1/16\nK:C\n(3CCC C2 (3CCC C2 C4 C4 |]\n"


def old_row():
    request = training_request(ABC, task="declared", sample_id="fixture")
    ex = encode_example(ABC, request=request,
                        provenance=dict(sample_id="fixture", group_id="one", split="train", source_ref={}))
    ex["source_label"]["standard"] = ex["task_label"]["standard"] = "dual-gradient-v0.4"
    ex["source_label"]["rhythm"] = ex["task_label"]["rhythm"] = 5
    ex["conditions"]["R"] = 5
    ex["prefix"] = condition_prefix(ex["conditions"])
    ex["training_abc"] = ex["prefix"] + ABC
    tok = ABCEventTokenizer()
    ex["token_ids"] = tok.encode(ex["training_abc"])
    n = len(tok.encode(ex["prefix"])) - 1
    ex["loss_mask"] = [0] * n + [1] * (len(ex["token_ids"]) - n)
    ex["segment_id"] = "fixture-segment"
    return dict(segment_id="fixture-segment", sample_id="fixture", group_id="one", split="train",
                role="train", pool="replay", prior_exposure="known_train_seen", example=ex)


class MigrationTests(unittest.TestCase):
    def test_grade_change_rebuilds_tokens_and_preserves_incomplete_end(self):
        old = old_row()
        old["example"]["is_original_end"] = False
        old["example"]["loss_mask"][-1] = 0
        result = relabel_row(old)
        ex = result["example"]
        self.assertEqual(ex["conditions"]["R"], 3)
        self.assertEqual(ex["source_label"]["standard"], STANDARD)
        self.assertEqual(ex["source_abc"], ABC)
        self.assertEqual(ABCEventTokenizer().decode(ex["token_ids"]), ex["prefix"] + ABC)
        self.assertEqual(ex["loss_mask"][-1], 0)
        self.assertFalse(ex["is_original_end"])
        self.assertEqual(old["example"]["conditions"]["R"], 5)

    def test_rebuilt_index_reads_exact_relabelled_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "source", Path(tmp) / "out"
            src.mkdir()
            write(src / "manifest.json", dict(format=FORMAT, release_id="old"))
            write(src / "index.json", [])
            (src / "examples.jsonl").write_text(canonical(old_row()) + "\n")
            report = rebuild_joint(src, out)
            self.assertEqual(report["transitions"]["R"], {"5->3": 1})
            entry = json.loads((out / "index.json").read_text())[0]
            _, ex = _read_bound(out, SegmentRef(**entry["ref"]), entry)
            self.assertEqual(ex["conditions"]["R"], 3)
            self.assertEqual(ex["task_label"]["rhythm_peak"], 3)

    def test_sampler_keeps_migrated_fact_incomplete_end_mask(self):
        old = old_row()
        request = training_request(ABC, task="scale_last_pitch", sample_id="fixture",
                                   target=dict(tonic="C", mode="gong", ending_pitch="C"))
        ex = encode_example(ABC, request=request, provenance=old["example"]["provenance"])
        ex["segment_id"] = old["segment_id"]
        ex["is_original_end"] = False
        ex["loss_mask"][-1] = 0
        old.update(example=ex, pool="fact")
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "source", Path(tmp) / "out"
            src.mkdir()
            write(src / "manifest.json", dict(format=FORMAT, release_id="old"))
            write(src / "index.json", [])
            (src / "examples.jsonl").write_text(canonical(old) + "\n")
            rebuild_joint(src, out)
            stream = JointStream(out, 42)
            stream.draws = 2  # The third scheduled draw is from the fact pool.
            _, loaded = stream.next_train()
            self.assertFalse(loaded["is_original_end"])
            self.assertEqual(loaded["loss_mask"][-1], 0)

    def test_rescoring_preserves_original_request_and_old_checks(self):
        row = dict(id="one", abc=ABC, termination="eos", conditions=old_row()["example"]["conditions"],
                   checks=dict(actual_R=5, R=True))
        updated = rescore_row(row, max_rhythm_peak=3)
        self.assertEqual(updated["conditions"]["R"], 5)
        self.assertEqual(updated["previous_checks"]["actual_R"], 5)
        self.assertEqual(updated["checks"]["actual_R"], 3)
        self.assertFalse(updated["checks"]["R"])
        self.assertTrue(updated["checks"]["R_peak_within_limit"])

    def test_fact_task_peak_uses_requested_mode(self):
        abc = "M:4/4\nL:1/4\nK:C\nC E C E | C4 |]\n"
        request = training_request(abc, task="scale_last_pitch", sample_id="pentatonic",
                                   target=dict(tonic="C", mode="gong", ending_pitch="C"))
        ex = encode_example(abc, request=request,
                            provenance=dict(sample_id="pentatonic", group_id="one",
                                            split="train", source_ref={}))
        self.assertEqual(ex["source_label"]["pitch_peak"], 1)
        self.assertEqual(ex["task_label"]["pitch_peak"], 2)
        self.assertEqual(ex["conditions"]["P"], 2)

    def test_missing_abc_remains_failed_and_summary_accepts_unscored_axis(self):
        row = dict(id="one", abc=None, termination="budget", conditions=dict(P=1, R=1),
                   checks=dict(error="decode failed", structure=False))
        updated = rescore_row(row, max_pitch_peak=1)
        self.assertFalse(updated["checks"]["P_peak_within_limit"])
        summary = summarize([updated])
        self.assertEqual(summary["P"]["scored"], 0)
        self.assertIsNone(summary["P"]["mae"])


if __name__ == "__main__":
    unittest.main()

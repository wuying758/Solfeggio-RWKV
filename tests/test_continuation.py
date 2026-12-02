"""Continuation sampling preserves group splits and resumes every balanced pool."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import contextlib
import io
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from solfege.generation.conditions import CandidateDeferred, encode_example, training_request, validate_request
from solfege.notation.events import ABCEventTokenizer
from solfege.training.core.schema import SegmentRef
from solfege.training.io import read, write, canonical
from solfege.training.pretrain.continuation import ContinuationStream, declared_target, prepare
from solfege.training.pretrain.corpus import make_example
from solfege.training.tonal.notation import rewrite_fact

ABC = "M:4/4\nL:1/4\nK:C\nC D E F | G F E D | C D E D | C4 |]\n"
MODAL = "M:4/4\nL:1/4\nK:DDor\nD E F G | A B c A | G F E D | D4 |]\n"


def fixture(root):
    corpus, tonal = root / "corpus", root / "tonal"
    corpus.mkdir(); tonal.mkdir()
    index = []
    for split, count in (("train", 6), ("validation", 1), ("test", 0)):
        with (corpus / f"{split}.jsonl").open("wb") as stream:
            for number in range(count):
                group = "modal-validation" if split == "train" and number == 5 else f"{split}-{number}"
                row = make_example(ABC, source="fixture", source_id=group, group=group,
                                   split=split, shift=0)
                # Distinct grade buckets exercise the sampler, independently of grading rules.
                row["label"]["pitch"] = number % 5 + 1
                row["label"]["rhythm"] = number % 5 + 1
                data = (canonical(row) + "\n").encode()
                ref = SegmentRef(row["segment_id"], row["sample_id"], group, split,
                                 f"{split}.jsonl", stream.tell(), len(data))
                index.append(asdict(ref)); stream.write(data)
    write(corpus / "index.json", index)
    write(corpus / "manifest.json", dict(format="deepear-abc-corpus-v2", release_id="fixture-corpus",
          context=1024, files=["train.jsonl", "validation.jsonl", "test.jsonl", "index.json"]))
    entries = []
    with (tonal / "rows.jsonl").open("wb") as stream:
        for split, group in (("train", "modal-train"), ("validation", "modal-validation")):
            request = training_request(MODAL, task="scale_last_pitch", sample_id=group,
                      target=dict(tonic="D", mode="dorian", ending_pitch="D"))
            row = rewrite_fact(encode_example(MODAL, request=request,
                  provenance=dict(sample_id=group, group_id=group, split=split, source_ref={})))
            data = (canonical(dict(example=row)) + "\n").encode()
            ref = SegmentRef(row["segment_id"], group, group, split, "rows.jsonl", stream.tell(), len(data))
            entries.append(dict(ref=asdict(ref), sample_id=group, group_id=group, pool="fact",
                  source_pool="fact", mode="dorian", role="train" if split == "train" else "development_fact"))
            stream.write(data)
    write(tonal / "index.json", entries)
    write(tonal / "manifest.json", dict(format="tonal-release-v1", representation="tonal-full-target-v1",
          release_id="fixture-tonal", files=["rows.jsonl", "index.json"]))
    return corpus, tonal


class ContinuationTests(unittest.TestCase):
    def test_complete_conditions_preserve_music_tokens_and_mask(self):
        row = make_example(ABC, source="fixture", source_id="dropout", group="train", split="train",
                           shift=0, drop_fields=("P", "R", "tonic", "mode", "B", "M", "Q"))
        result = declared_target(row)
        tok = ABCEventTokenizer()
        old_boundary = len(tok.encode(row["prefix"])) - 1
        new_boundary = len(tok.encode(result["prefix"])) - 1
        self.assertEqual(validate_request(result["conditions"]), result["conditions"])
        self.assertEqual(result["conditions"]["P"], row["label"]["pitch"])
        self.assertEqual(result["conditions"]["R"], row["label"]["rhythm"])
        self.assertEqual(result["conditions"]["tonic"], "C")
        self.assertEqual(result["conditions"]["B"], 4)
        self.assertEqual(result["token_ids"][new_boundary:], row["token_ids"][old_boundary:])
        self.assertEqual(result["loss_mask"][new_boundary:], row["loss_mask"][old_boundary:])
        self.assertEqual(result["loss_mask"][:new_boundary], [0] * new_boundary)
        self.assertEqual(tok.decode(result["token_ids"]), result["prefix"] + ABC)
        self.assertEqual(row["conditions"]["P"], "*")

    def test_old_standard_cannot_enter_new_target_pools(self):
        row = make_example(ABC, source="fixture", source_id="old", group="train", split="train", shift=0)
        row["label"]["standard"] = "dual-gradient-v0.3"
        with self.assertRaises(CandidateDeferred) as caught:
            declared_target(row)
        self.assertEqual(caught.exception.reason, "unclassified_target")

    def test_long_target_is_excluded_without_cropping(self):
        args = dict(source="fixture", source_id="long", group="train", split="train", shift=0)
        base = make_example("T:a\n" + ABC, **args)
        row = make_example("T:" + "a" * (1025 - len(base["token_ids"])) + "\n" + ABC, **args)
        self.assertEqual(len(row["token_ids"]), 1024)
        with self.assertRaises(CandidateDeferred) as caught:
            declared_target(row)
        self.assertEqual(caught.exception.reason, "context_overflow")

    def test_aligned_targets_keep_replay_and_restore_independently(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            corpus, tonal = fixture(root)
            prepare(corpus, tonal, root / "old")
            prepare(corpus, tonal, root / "v2", target_protocol="joint-v2")
            old = ContinuationStream(root / "old", 42)
            a = ContinuationStream(root / "v2", 42)
            self.assertNotEqual(a.manifest["release_id"], old.manifest["release_id"])
            for _ in range(16):
                ref, row = a.next_train()
                self.assertNotEqual(ref.group_id, "modal-validation")
                if a.last_draw["pool"] == "replay":
                    self.assertNotIn("v", row["conditions"])
                else:
                    self.assertEqual(row["conditions"]["v"], 2)
            b = ContinuationStream(root / "v2", 42)
            b.load_state_dict(a.state_dict())
            for _ in range(9):
                self.assertEqual(a.next_train(), b.next_train())
            with self.assertRaisesRegex(ValueError, "dataset/seed mismatch"):
                a.load_state_dict(old.state_dict())
            self.assertEqual(a.validation_roles, ("replay", "declared", "modal"))
            declared = list(a.validation_rows(role="declared"))
            self.assertEqual(len(declared), 1)
            self.assertEqual(declared[0][1]["conditions"]["v"], 2)

    def test_balanced_cycle_excludes_holdout_and_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            corpus, tonal = fixture(root)
            prepare(corpus, tonal, root / "mix")
            a = ContinuationStream(root / "mix", 42)
            pools = Counter()
            for _ in range(40):
                ref, row = a.next_train()
                self.assertNotEqual(ref.group_id, "modal-validation")
                self.assertEqual(ref.split, "train")
                pools[a.last_draw["pool"]] += 1
            self.assertEqual(pools, dict(replay=20, pitch=5, rhythm=5, mode=5, phrase=5))
            for axis in ("pitch", "rhythm"):
                for grade in range(1, 6):
                    self.assertEqual(a.counts[f"{axis}/{grade}"], 1)
            b = ContinuationStream(root / "mix", 42)
            b.load_state_dict(a.state_dict())
            for _ in range(19):
                self.assertEqual(a.next_train(), b.next_train())
                self.assertEqual(a.state_dict(), b.state_dict())
            validation = list(a.validation_rows())
            self.assertEqual(len(validation), 2)
            self.assertEqual(len(list(a.validation_rows(role="replay"))), 1)
            self.assertEqual(len(list(a.validation_rows(role="modal"))), 1)
            self.assertIn("modal-validation", {ref.group_id for ref, _ in validation})

    def test_changed_source_release_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            corpus, tonal = fixture(root)
            prepare(corpus, tonal, root / "mix")
            manifest = read(corpus / "manifest.json")
            manifest["release_id"] = "replacement"
            write(corpus / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "source dataset changed"):
                ContinuationStream(root / "mix", 42)


if __name__ == "__main__":
    unittest.main()

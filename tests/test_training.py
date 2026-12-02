"""Check accumulation and recovery independently of CUDA compilation."""

from dataclasses import replace
from pathlib import Path
import contextlib
import copy
import io
import random
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from solfege.training.core.checkpoint import load_checkpoint
from solfege.training.core.data import collate
from solfege.training.core.schema import SegmentRef, TrainConfig, X070Config
from solfege.training.engine import make_optimizer, train_loop, update_window
from solfege.training.conditional.stream import SamplingExhausted


def config():
    return TrainConfig(X070Config(layers=2, width=64, context=32), "train", 1, 2, 4,
                       1, 1e-3, 1e-4, (0.9, 0.99), 1e-8, 0.01, 1.0, 1e-4, 42, 2, 2)


class TinyModel(torch.nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.emb = torch.nn.Embedding(295, 12)
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(12, 295)

    def forward(self, ids):
        return self.head(self.dropout(self.emb(ids)))


def row(number, length):
    ids = [1] + [3 + number] * length + [2]
    ref = SegmentRef(str(number), str(number), str(number), "train", "train.jsonl", 0, 1)
    return ref, dict(token_ids=ids, loss_mask=[0] + [1] * (len(ids) - 1), is_original_end=True)


class Stream:
    def __init__(self, capacity=None, release="fixture"):
        self.manifest = dict(release_id=release)
        self.rng = random.Random(42)
        self.draws = 0
        self.capacity = capacity

    def next_train(self):
        if self.capacity is not None and self.draws >= self.capacity:
            raise SamplingExhausted("fixture exhausted")
        number = self.rng.randrange(20)
        self.draws += 1
        return row(number, number % 4 + 1)

    def validation_rows(self):
        return iter([row(5, 2), row(7, 4)])

    def state_dict(self):
        return dict(release_id=self.manifest["release_id"], rng=self.rng.getstate(), draws=self.draws)

    def load_state_dict(self, state):
        if state["release_id"] != self.manifest["release_id"]:
            raise ValueError("dataset mismatch")
        self.draws = state["draws"]
        self.rng.setstate(state["rng"])


class TrainingTests(unittest.TestCase):
    def test_accumulation_matches_token_weighted_batch(self):
        torch.manual_seed(1)
        a = TinyModel(dropout=0)
        b = copy.deepcopy(a)
        rows = [row(1, 1), row(2, 7)]
        batches = [collate([r], context=32, device="cpu") for r in rows]
        whole = collate(rows, context=32, device="cpu")
        update_window(a, make_optimizer(a, config()), batches, config=config(), device="cpu")
        update_window(b, make_optimizer(b, config()), [whole], config=config(), device="cpu")
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, atol=1e-7, rtol=1e-6)

    def test_resume_in_new_directory_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            torch.manual_seed(123)
            full = TinyModel()
            train_loop(config(), Stream(), full, root / "full", stage="pretrain", device="cpu")
            torch.manual_seed(123)
            short = TinyModel()
            train_loop(config(), Stream(), short, root / "short", stage="pretrain", device="cpu", stop_after=2)
            saved = root / "short/last.pt"
            torch.manual_seed(987)
            resumed = TinyModel()
            train_loop(config(), Stream(), resumed, root / "relocated", stage="pretrain", device="cpu", resume=saved)
            for name, tensor in full.state_dict().items():
                self.assertTrue(torch.equal(tensor, resumed.state_dict()[name]), name)
            a = load_checkpoint(root / "full/last.pt")
            b = load_checkpoint(root / "relocated/last.pt")
            self.assertEqual(a["progress"], b["progress"])
            self.assertEqual(a["sampler_state"], b["sampler_state"])
            self.assertEqual(saved.resolve().name, "update-000002.pt")
            self.assertEqual((root / "relocated/last.pt").resolve().name, "update-000004.pt")

    def test_exhaustion_saves_last_complete_update_and_rolls_back_partial_batch(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            result = train_loop(config(), Stream(capacity=5), TinyModel(), Path(directory) / "run",
                                stage="pretrain", device="cpu")
            state = load_checkpoint(result["checkpoint"])
            self.assertEqual(result["status"], "sampling_exhausted")
            self.assertEqual(state["progress"]["update"], 2)
            self.assertEqual(state["sampler_state"]["draws"], 4)

    def test_resume_rejects_different_dataset(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            train_loop(config(), Stream(), TinyModel(), root / "first", stage="pretrain", device="cpu", stop_after=2)
            with self.assertRaisesRegex(ValueError, "dataset mismatch"):
                train_loop(config(), Stream(release="other"), TinyModel(), root / "new", stage="pretrain",
                           device="cpu", resume=root / "first/last.pt")

    def test_source_starts_new_optimizer_progress_and_records_base(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            train_loop(config(), Stream(), TinyModel(), root / "base", stage="pretrain", device="cpu")
            base = root / "base/last.pt"
            train_loop(config(), Stream(), TinyModel(), root / "continued", stage="pretrain",
                       device="cpu", source=base, stop_after=1)
            state = load_checkpoint(root / "continued/last.pt")
            self.assertEqual(state["progress"]["update"], 1)
            self.assertEqual(state["sampler_state"]["draws"], 2)
            self.assertEqual(state["identity"]["source"]["update"], 4)
            self.assertEqual(state["identity"]["source"]["checkpoint"], str(base.resolve()))
            self.assertTrue(all(int(s["step"]) == 1 for s in state["optimizer"]["state"].values()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

"""Group-balanced indexed reads; corruption checked at selection, no corpus rescan."""

from bisect import bisect
import json
from pathlib import Path
import random
from solfege.training.core.schema import SegmentRef
from solfege.training.core.data import validate_row
from solfege.training.io import safe_relative
from solfege.notation.events import ABCEventTokenizer

CLASSICAL = (
    "bach370",
    "humdrum_bach",
    "humdrum_corelli",
    "humdrum_haydn",
    "humdrum_mozart",
    "openscore_lieder",
)


class CorpusStream:

    def __init__(self, root, seed):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf8"))
        if self.manifest["format"] != "deepear-abc-corpus-v2":
            raise ValueError("wrong corpus format")
        refs = [
            SegmentRef(**r)
            for r in json.loads((self.root / "index.json").read_text(encoding="utf8"))
        ]
        self.groups = {}
        self.validation = []
        self.rng = random.Random(seed)
        self.draws = 0
        self.tok = ABCEventTokenizer()
        self.weights = []
        splits = {}
        for ref in refs:
            if splits.setdefault(ref.group_id, ref.split) != ref.split:
                raise ValueError("group crosses split")
            if ref.split == "train":
                self.groups.setdefault(ref.group_id, {}).setdefault(ref.sample_id, []).append(ref)
            elif ref.split == "validation":
                self.validation.append(ref)
        self.group_ids = sorted(self.groups)
        if not self.group_ids or not self.validation:
            raise ValueError("empty training or validation")
        cumulative = 0
        for gid in self.group_ids:
            source = next(iter(self.groups[gid])).split(":", 1)[0]
            cumulative += 8 if source in CLASSICAL else 1
            self.weights.append(cumulative)
        self.total_weight = cumulative

    def _read(self, ref):
        if ref.relative_path not in self.manifest["files"]:
            raise ValueError("unbound row file")
        path = safe_relative(self.root, ref.relative_path)
        if ref.byte_offset < 0 or not 0 < ref.byte_length < 10000000:
            raise ValueError("invalid row range")
        with path.open("rb") as f:
            f.seek(ref.byte_offset)
            body = f.read(ref.byte_length)
        row = json.loads(body)
        validate_row(row, self.manifest["context"])
        if any(
            (row[k] != getattr(ref, k) for k in ("segment_id", "sample_id", "group_id", "split"))
        ):
            raise ValueError("identity changed")
        if self.tok.decode(row["token_ids"]) != row["training_abc"]:
            raise ValueError("ABC token mismatch")
        return (ref, row)

    def next_train(self):
        gid = self.group_ids[bisect(self.weights, self.rng.randrange(self.total_weight))]
        samples = self.groups[gid]
        sid = self.rng.choice(sorted(samples))
        row = self._read(self.rng.choice(samples[sid]))
        self.draws += 1
        return row

    def validation_rows(self):
        for ref in self.validation:
            yield self._read(ref)

    def state_dict(self):
        return dict(
            release_id=self.manifest["release_id"], draws=self.draws, rng=self.rng.getstate()
        )

    def load_state_dict(self, state):
        if state["release_id"] != self.manifest["release_id"]:
            raise ValueError("resume corpus mismatch")
        self.draws = state["draws"]
        self.rng.setstate(state["rng"])

"""Group-first sampling with a committed global exposure cap and no fallback."""

import json
from pathlib import Path
import random
from collections import defaultdict
from solfege.training.conditional.selection import verify_selection, POLICY
from solfege.training.pretrain.stream import CorpusStream
from solfege.training.core.schema import SegmentRef
from solfege.training.core.data import validate_row
from solfege.notation.events import ABCEventTokenizer


class SamplingExhausted(RuntimeError):
    pass


class ConditionStream:

    def __init__(self, selection: Path, corpus: Path, seed: int):
        self.root = Path(selection).resolve()
        self.source = CorpusStream(corpus, seed)
        self.manifest = verify_selection(self.root, corpus, source=self.source)
        self.rng = random.Random(seed)
        self.draws = 0
        self.p_cursor = 0
        self.r_cursor = 0
        self.groups = {}
        self.buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        refs = [
            SegmentRef(**r)
            for r in json.loads((self.root / "index.json").read_text(encoding="utf8"))
        ]
        with (self.root / "train.jsonl").open("rb") as source_file:
            for ref in refs:
                source_file.seek(ref.byte_offset)
                row = json.loads(source_file.read(ref.byte_length))
                if row["segment_id"] != ref.segment_id:
                    raise ValueError("condition index identity mismatch")
                self.groups.setdefault(ref.group_id, {}).setdefault(ref.sample_id, []).append(ref)
                for bucket in (
                    ("mode", row["conditions"]["mode"]),
                    ("P", row["conditions"]["P"]),
                    ("R", row["conditions"]["R"]),
                ):
                    self.buckets[bucket][ref.group_id][ref.sample_id].append(ref)
        self.p_levels = sorted((k[1] for k in self.buckets if k[0] == "P"))
        self.r_levels = sorted((k[1] for k in self.buckets if k[0] == "R"))
        if any((not self.buckets.get(("mode", m)) for m in ("major", "natural_minor"))):
            raise ValueError("both modes required for general replay")
        self.counts = {g: 0 for g in self.groups}
        self.last_draw = None

    def _read(self, ref):
        with (self.root / "train.jsonl").open("rb") as f:
            f.seek(ref.byte_offset)
            body = f.read(ref.byte_length)
        row = json.loads(body)
        validate_row(row, 1024)
        if any(
            (row[k] != getattr(ref, k) for k in ("segment_id", "sample_id", "group_id", "split"))
        ):
            raise ValueError("selected identity changed")
        if ABCEventTokenizer().decode(row["token_ids"]) != row["training_abc"]:
            raise ValueError("selected ABC mismatch")
        return (ref, row)

    def next_train(self):
        saved = self.rng.getstate()
        try:
            branch = POLICY["cycle"][self.draws % 8]
            if branch == "general":
                axis = "mode"
                value = self.rng.choice(("major", "natural_minor"))
            else:
                axis = branch
                levels = self.p_levels if branch == "P" else self.r_levels
                value = levels[(self.p_cursor if branch == "P" else self.r_cursor) % len(levels)]
            pool = self.buckets[axis, value]
            active = sorted((g for g in pool if self.counts[g] < 32))
            if not active:
                raise SamplingExhausted(
                    f"preassigned {axis}/{value} exhausted at draw {self.draws}; no fallback"
                )
            gid = self.rng.choice(active)
            sid = self.rng.choice(sorted(pool[gid]))
            ref = self.rng.choice(pool[gid][sid])
            result = self._read(ref)
        except BaseException:
            self.rng.setstate(saved)
            raise
        self.draws += 1
        self.counts[gid] += 1
        if branch == "P":
            self.p_cursor += 1
        elif branch == "R":
            self.r_cursor += 1
        self.last_draw = dict(branch=branch, bucket=value, group=gid)
        return result

    def validation_rows(self):
        return self.source.validation_rows()

    def state_dict(self):
        return dict(
            release_id=self.manifest["release_id"],
            policy=POLICY,
            draws=self.draws,
            p_cursor=self.p_cursor,
            r_cursor=self.r_cursor,
            counts=dict(self.counts),
            rng=self.rng.getstate(),
        )

    def load_state_dict(self, state):
        if (
            set(state) != set(self.state_dict())
            or state["release_id"] != self.manifest["release_id"]
            or state["policy"] != POLICY
        ):
            raise ValueError("sampler identity mismatch")
        counts = state["counts"]
        draws = state["draws"]
        if set(counts) != set(self.counts) or any(
            (type(v) is not int or not 0 <= v <= 32 for v in counts.values())
        ):
            raise ValueError("invalid exposure counts")
        if type(draws) is not int or draws != sum(counts.values()):
            raise ValueError("invalid draw count")
        p = draws // 8 * 2 + min(2, max(0, draws % 8 - 4))
        r = draws // 8 * 2 + min(2, max(0, draws % 8 - 6))
        if (
            type(state["p_cursor"]) is not int
            or type(state["r_cursor"]) is not int
            or (state["p_cursor"], state["r_cursor"]) != (p, r)
        ):
            raise ValueError("invalid bucket cursor")

        def tuples(v):
            return tuple((tuples(x) for x in v)) if isinstance(v, (list, tuple)) else v

        candidate = random.Random()
        candidate.setstate(tuples(state["rng"]))
        self.draws = draws
        self.p_cursor = p
        self.r_cursor = r
        self.counts = dict(counts)
        self.rng = candidate

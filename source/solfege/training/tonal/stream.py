"""Frozen complete-update schedules with shared source-family exposure caps."""

from collections import Counter, defaultdict
from copy import deepcopy
import random
from pathlib import Path
from solfege.generation.conditions import FACT_MODES
from solfege.training.joint_data.stream import SamplingExhausted
from solfege.training.io import read


def plan_schedule(entries, *, seed, max_updates=500):
    if (
        type(seed) is not int
        or seed < 0
        or type(max_updates) is not int
        or (not 1 <= max_updates <= 500)
    ):
        raise ValueError("invalid schedule settings")
    modes = sorted(FACT_MODES)
    buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, e in enumerate(entries):
        if e["role"] == "train":
            bucket = e["mode"] if e["pool"] == "fact" else "replay"
            buckets[bucket][e["group_id"]][e["sample_id"]].append(i)
    groups = {}
    memberships = defaultdict(list)
    for bucket, families in buckets.items():
        groups[bucket] = []
        for group, parents in sorted(families.items()):
            rows = [i for members in parents.values() for i in members]
            replay = [i for i in rows if entries[i]["source_pool"] == "replay"]
            item = [group, rows, replay]
            groups[bucket].append(item)
            memberships[group].append((groups[bucket], item))
    rng = random.Random(seed)
    counts = Counter()
    supp = Counter()
    indices = []
    reason = "maximum_budget"
    for step in range(max_updates):
        before = (rng.getstate(), counts.copy(), supp.copy(), len(indices))
        try:
            for j in range(8):
                n = len(indices)
                bucket = modes[n // 2 % 9] if n % 2 == 0 else "replay"
                if not groups[bucket]:
                    raise SamplingExhausted("scheduled_bucket_exhausted", bucket, len(indices))
                g, eligible, _ = rng.choice(groups[bucket])
                sid = rng.choice(sorted({entries[i]["sample_id"] for i in eligible}))
                choice = rng.choice([i for i in eligible if entries[i]["sample_id"] == sid])
                indices.append(choice)
                counts[g] += 1
                supplemental = entries[choice]["source_pool"] != "replay"
                if supplemental:
                    supp[g] += 1
                if counts[g] == 32 or (supplemental and supp[g] == 8):
                    for pool, item in memberships[g]:
                        if item not in pool:
                            continue
                        if counts[g] == 32:
                            pool.remove(item)
                        else:
                            item[1] = item[2]
                            if not item[1]:
                                pool.remove(item)
        except SamplingExhausted as error:
            rng.setstate(before[0])
            counts, supp = before[1:3]
            indices = indices[: before[3]]
            reason = str(error)
            break
    updates = len(indices) // 8
    return dict(
        version=1,
        seed=seed,
        max_updates=updates,
        first_boundary=min(250, updates),
        draws=len(indices),
        indices=indices,
        counts=dict(counts),
        supplemental_counts=dict(supp),
        reason=reason,
        status="ready" if updates >= 100 else "insufficient_data",
    )


class TonalStream:

    def __init__(self, root, seed):
        from solfege.training.tonal.release import verify_tonal

        self.root = Path(root).resolve()
        self.manifest = verify_tonal(self.root)
        self.index = read(self.root / "index.json")
        self.schedule = plan_schedule(self.index, seed=seed)
        if seed != self.schedule["seed"]:
            raise ValueError("schedule seed mismatch")
        self.seed = seed
        self.draws = 0
        self.counts = {}
        self.supplemental_counts = {}
        self.last_draw = None

    def _read(self, i):
        from solfege.training.tonal.release import read_entry

        return read_entry(self.root, self.index[i])

    def next_train(self):
        if self.draws >= self.schedule["draws"]:
            raise SamplingExhausted("frozen_schedule_exhausted", "all", self.draws)
        e = self.index[self.schedule["indices"][self.draws]]
        result = self._read(self.schedule["indices"][self.draws])
        g = e["group_id"]
        self.counts[g] = self.counts.get(g, 0) + 1
        if e["source_pool"] != "replay":
            self.supplemental_counts[g] = self.supplemental_counts.get(g, 0) + 1
        self.draws += 1
        self.last_draw = dict(pool=e["pool"], group=g, mode=e["mode"])
        return result

    def state_dict(self):
        return dict(
            version=1,
            release_id=self.manifest["release_id"],
            seed=self.seed,
            draws=self.draws,
            counts=dict(self.counts),
            supplemental_counts=dict(self.supplemental_counts),
            last_draw=deepcopy(self.last_draw),
        )

    def load_state_dict(self, state):
        n = state.get("draws")
        if type(n) is not int or not 0 <= n <= self.schedule["draws"]:
            raise ValueError("invalid schedule cursor")
        counts = Counter()
        supp = Counter()
        last = None
        for i in self.schedule["indices"][:n]:
            e = self.index[i]
            g = e["group_id"]
            counts[g] += 1
            if e["source_pool"] != "replay":
                supp[g] += 1
            last = dict(pool=e["pool"], group=g, mode=e["mode"])
        expected = dict(
            version=1,
            release_id=self.manifest["release_id"],
            seed=self.seed,
            draws=n,
            counts=dict(counts),
            supplemental_counts=dict(supp),
            last_draw=last,
        )
        if state != expected:
            raise ValueError("schedule state/exposure mismatch")
        self.draws = n
        self.counts = dict(counts)
        self.supplemental_counts = dict(supp)
        self.last_draw = last

    def validation_rows(self, *, role):
        if role not in ("development_declared", "development_fact"):
            raise ValueError("development roles only")
        for i, e in enumerate(self.index):
            if e["role"] == role:
                yield self._read(i)

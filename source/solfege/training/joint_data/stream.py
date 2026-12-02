"""Group-balanced sampling with replay and modal examples."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
from solfege.training.core.schema import SegmentRef
from solfege.training.io import need
from solfege.training.joint_data.release import verify_release, _read_bound
from solfege.training.joint_data.policy import build_policy


class SamplingExhausted(RuntimeError):

    def __init__(self, reason, bucket, draws):
        self.reason = reason
        self.bucket = bucket
        self.draws = draws
        super().__init__(f"{reason}: {bucket}, successful_draws={draws}")


def tuples(value):
    return tuple((tuples(v) for v in value)) if isinstance(value, list) else value


def cycle_counts(cycle, n):
    q, r = divmod(n, len(cycle))
    result = Counter({x: cycle.count(x) * q for x in cycle})
    result.update(cycle[:r])
    return result


class JointStream:

    def __init__(self, root, seed):
        need(type(seed) is int and seed >= 0, "invalid_seed")
        self.root = Path(root).resolve()
        self.manifest = verify_release(self.root)
        self.index = json.loads((self.root / "index.json").read_bytes())
        self.policy = build_policy(self.index)
        self.seed = seed
        self.rng = random.Random(seed)
        self.draws = 0
        self.train = [i for i in self.index if i["ref"]["split"] == "train"]
        need(bool(self.train), "empty_joint_train")
        self.counts = {g: 0 for g in sorted({i["ref"]["group_id"] for i in self.train})}
        self.supplemental_counts = {
            g: 0
            for g in sorted({i["ref"]["group_id"] for i in self.train if i["pool"] != "replay"})
        }
        self.cursors = dict(replay=0, general=0, P=0, R=0)
        self.last_draw = None

    def next_train(self):
        rng = random.Random()
        rng.setstate(self.rng.getstate())
        cursors = dict(self.cursors)
        pool = self.policy["cycle"][self.draws % len(self.policy["cycle"])]
        selected = [i for i in self.train if i["pool"] == pool]
        branch = pool
        bucket = pool
        if pool == "fact":
            weights = self.policy["fact_weights"]
            total = sum(weights.values())
            if not total:
                raise SamplingExhausted("empty_scheduled_bucket", "fact", self.draws)
            pick = rng.randrange(total)
            mode = None
            for m, w in sorted(weights.items()):
                if pick < w:
                    mode = m
                    break
                pick -= w
            selected = [i for i in selected if i["mode"] == mode]
            bucket = "fact/" + mode
        elif pool == "replay":
            branch = self.policy["replay_cycle"][cursors["replay"] % 8]
            cursors["replay"] += 1
            pairs = self.policy["replay_pairs"]
            if not pairs:
                raise SamplingExhausted("empty_scheduled_bucket", "replay/" + branch, self.draws)
            pair = pairs[cursors[branch] % len(pairs)]
            cursors[branch] += 1
            selected = [i for i in selected if [i["P"], i["R"]] == pair]
            bucket = "replay/" + branch + "/P" + str(pair[0]) + "R" + str(pair[1])
        available = sorted(
            {
                i["ref"]["group_id"]
                for i in selected
                if self.counts[i["ref"]["group_id"]] < self.policy["group_cap"]
                and (
                    pool == "replay"
                    or self.supplemental_counts[i["ref"]["group_id"]]
                    < self.policy["supplemental_group_cap"]
                )
            }
        )
        if not available:
            raise SamplingExhausted("scheduled_bucket_exhausted", bucket, self.draws)
        group = rng.choice(available)
        selected = [i for i in selected if i["ref"]["group_id"] == group]
        sid = rng.choice(sorted({i["ref"]["sample_id"] for i in selected}))
        entries = sorted(
            (i for i in selected if i["ref"]["sample_id"] == sid),
            key=lambda i: i["ref"]["segment_id"],
        )
        entry = rng.choice(entries)
        result = _read_bound(self.root, SegmentRef(**entry["ref"]), entry)
        ref, row = result
        if (row["conditions"]["task"] == "scale_last_pitch"
                and row.get("representation") != "tonal-full-target-v1"):
            # Fact-mode examples need the requested mode's K: field supervised.
            # The archived joint release keeps the original source header; rewrite
            # only that header here while preserving the source melody and labels.
            from solfege.training.tonal.notation import rewrite_fact, rewrite_fact_header

            try:
                row = rewrite_fact(row)
            except ValueError:
                row = rewrite_fact_header(row)
            result = (ref, row)
        self.rng.setstate(rng.getstate())
        self.cursors = cursors
        self.counts[group] += 1
        if pool != "replay":
            self.supplemental_counts[group] += 1
        self.draws += 1
        self.last_draw = dict(
            pool=pool, branch=branch, bucket=bucket, group=group, mode=entry["mode"]
        )
        return result

    def state_dict(self):
        return dict(
            version=1,
            release_id=self.manifest["release_id"],
            seed=self.seed,
            draws=self.draws,
            rng=json.loads(json.dumps(self.rng.getstate())),
            cursors=dict(self.cursors),
            counts=dict(self.counts),
            supplemental_counts=dict(self.supplemental_counts),
            last_draw=deepcopy(self.last_draw),
        )

    def load_state_dict(self, state):
        if state["release_id"] != self.manifest["release_id"] or state["seed"] != self.seed:
            raise ValueError("sampler dataset/seed mismatch")
        self.rng.setstate(tuples(state["rng"]))
        self.draws = state["draws"]
        self.cursors = dict(state["cursors"])
        self.counts = dict(state["counts"])
        self.supplemental_counts = dict(state["supplemental_counts"])
        self.last_draw = deepcopy(state["last_draw"])

    def validation_rows(self, *, role):
        need(
            role
            in (
                "development_declared",
                "development_fact",
                "seen_regression",
                "test_declared",
                "test_fact",
            ),
            "unknown_evaluation_role",
        )
        for entry in self.index:
            if entry["role"] == role:
                yield _read_bound(self.root, SegmentRef(**entry["ref"]), entry)

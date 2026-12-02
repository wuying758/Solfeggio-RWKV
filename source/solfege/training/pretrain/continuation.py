"""Indexed replay with balanced difficulty, modal targets and complete short tunes."""

from bisect import bisect
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import os
import random

from solfege.generation.conditions import CandidateDeferred, condition_prefix
from solfege.notation.events import ABCEventTokenizer
from solfege.notation.parser import analyze_abc, meter_capacity
from solfege.notation.tonality import info
from solfege.rules.score import STANDARD
from solfege.training.core.data import validate_row
from solfege.training.core.schema import SegmentRef
from solfege.training.io import canonical, read, write
from solfege.training.pretrain.stream import CLASSICAL, CorpusStream
from solfege.training.tonal.release import read_entry, verify_tonal

FORMAT = "rwkv-abc-continuation-v1"
CYCLE = ("replay", "pitch", "replay", "rhythm", "replay", "mode", "replay", "phrase")


def eligible_target(row):
    label = row["label"]
    return (label["standard"] == STANDARD and label["status"] == "classified"
            and not label["holds"] and label["tonality"]["scale_compatible"] is True)


def declared_target(row):
    """Restore complete v2 conditions while preserving the entire music and its mask."""
    label = row["label"]
    if not eligible_target(row):
        raise CandidateDeferred("unclassified_target")
    if len(label["meter"]["sequence"]) != 1:
        raise CandidateDeferred("multiple_meters")
    request = dict(v=2, task="declared", key_evidence="declared", P=label["pitch"],
                   R=label["rhythm"], tonic=label["tonality"]["tonic"],
                   mode=label["tonality"]["mode"], scale=True,
                   B=label["length"]["target_bars"], M=label["meter"]["initial"],
                   Q=row["conditions"]["Q"] if row["conditions"]["Q"] != "UNKNOWN" else "*")
    prefix = condition_prefix(request)
    tok = ABCEventTokenizer()
    old_boundary = len(tok.encode(row["prefix"])) - 1
    new_prefix = tok.encode(prefix)[:-1]
    ids = new_prefix + row["token_ids"][old_boundary:]
    if len(ids) > 1024:
        raise CandidateDeferred("context_overflow")
    result = dict(row, conditions=request, prefix=prefix,
                  training_abc=prefix + row["training_abc"][len(row["prefix"]):],
                  token_ids=ids, loss_mask=[0] * len(new_prefix) + row["loss_mask"][old_boundary:])
    validate_row(result, 1024)
    return result


def complete_short_tune(row):
    """Keep whole 4/8/16-bar tunes with a sustained final tonic."""
    label = row["label"]
    if label["length"]["target_bars"] not in (4, 8, 16) or not row["is_original_end"]:
        return False
    parsed = analyze_abc(row["training_abc"][len(row["prefix"]):])
    notes = [n for n in parsed["notation_notes"] if n["pitch"] is not None and not n["grace"]]
    tonic = info(label["tonality"]["tonic"], label["tonality"]["mode"])[0]
    capacity = meter_capacity(label["meter"]["initial"])
    return bool(notes and capacity and notes[-1]["pitch"] % 12 == tonic
                and Fraction(notes[-1]["duration_quarters"]) >= capacity / 2)


def prepare(corpus, tonal, out, target_protocol="corpus-v1"):
    if target_protocol not in ("corpus-v1", "joint-v2"):
        raise ValueError("unknown continuation target protocol")
    corpus, tonal, out = (Path(p).resolve() for p in (corpus, tonal, out))
    out.mkdir(parents=True, exist_ok=False)
    base_manifest = read(corpus / "manifest.json")
    modal_manifest = verify_tonal(tonal)
    modal_index = read(tonal / "index.json")
    modal_holdout = {e["group_id"] for e in modal_index if e["role"] != "train"}
    base_index = read(corpus / "index.json")
    base_holdout = {e["group_id"] for e in base_index if e["split"] != "train"}
    base_train = {e["group_id"] for e in base_index if e["split"] == "train"}
    if base_train & base_holdout:
        raise ValueError("corpus group crosses splits")
    excluded = sorted(modal_holdout & base_train)
    del base_index
    pools = {name: defaultdict(list) for name in ("pitch", "rhythm", "mode", "phrase")}
    excluded_targets = Counter()
    with (corpus / "train.jsonl").open("rb") as stream:
        offset = 0
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            ref = dict(segment_id=row["segment_id"], sample_id=row["sample_id"],
                       group_id=row["group_id"], split="train", relative_path="train.jsonl",
                       byte_offset=offset, byte_length=len(line))
            offset += len(line)
            label = row["label"]
            if row["shift"] == 0 and row["group_id"] not in modal_holdout and eligible_target(row):
                if target_protocol == "joint-v2":
                    try:
                        declared_target(row)
                    except CandidateDeferred as error:
                        excluded_targets[error.reason] += 1
                        continue
                item = dict(source="corpus", ref=ref)
                pools["pitch"][str(label["pitch"])].append(item)
                pools["rhythm"][str(label["rhythm"])].append(item)
                if complete_short_tune(row):
                    pools["phrase"]["complete"].append(item)
            if number % 100000 == 0:
                print(canonical(dict(stage="continuation-index", rows=number)), flush=True)
    for entry in modal_index:
        if entry["role"] != "train" or entry["pool"] != "fact":
            continue
        if entry["group_id"] in base_holdout | modal_holdout:
            raise ValueError("modal training group overlaps holdout")
        pools["mode"][entry["mode"]].append(dict(source="tonal", ref=entry["ref"], entry=entry))
    for axis in ("pitch", "rhythm"):
        if set(pools[axis]) != set("12345"):
            raise ValueError(f"incomplete {axis} coverage")
    if not pools["mode"] or not pools["phrase"]:
        raise ValueError("empty modal or complete-tune pool")
    pools = {axis: dict(buckets) for axis, buckets in pools.items()}
    coverage = {axis: {key: dict(rows=len(items),
                groups=len({e["ref"]["group_id"] for e in items}),
                parents=len({e["ref"]["sample_id"] for e in items}))
                for key, items in sorted(buckets.items())} for axis, buckets in pools.items()}
    settings = dict(format=FORMAT, corpus=os.path.relpath(corpus, out),
                    tonal=os.path.relpath(tonal, out), cycle=CYCLE,
                    sources=dict(corpus=base_manifest["release_id"], tonal=modal_manifest["release_id"]),
                    excluded_replay_groups=excluded, standard=STANDARD)
    if target_protocol == "joint-v2":
        settings.update(target_protocol=target_protocol, excluded_targets=dict(excluded_targets))
    payload = canonical(dict(settings=settings, pools=pools))
    write(out / "pools.json", pools)
    write(out / "coverage.json", coverage)
    write(out / "manifest.json", dict(settings, release_id=hashlib.sha256(payload.encode()).hexdigest()[:20]))
    return dict(path=str(out), coverage=coverage, excluded_replay_groups=len(excluded))


def grouped(items):
    groups = defaultdict(lambda: defaultdict(list))
    for item in items:
        groups[item["ref"]["group_id"]][item["ref"]["sample_id"]].append(item)
    return [(gid, [sorted(rows, key=lambda e: e["ref"]["segment_id"])
                   for _, rows in sorted(parents.items())]) for gid, parents in sorted(groups.items())]


class ContinuationStream:
    validation_roles = ("replay", "modal")

    def __init__(self, root, seed):
        self.root = Path(root).resolve()
        self.manifest = read(self.root / "manifest.json")
        if self.manifest["format"] != FORMAT:
            raise ValueError("expected continuation data")
        self.target_protocol = self.manifest.get("target_protocol", "corpus-v1")
        if self.target_protocol not in ("corpus-v1", "joint-v2"):
            raise ValueError("unknown continuation target protocol")
        if self.target_protocol == "joint-v2":
            self.validation_roles = ("replay", "declared", "modal")
        self.corpus = CorpusStream(self.root / self.manifest["corpus"], seed)
        self.tonal = (self.root / self.manifest["tonal"]).resolve()
        current = dict(corpus=self.corpus.manifest["release_id"], tonal=verify_tonal(self.tonal)["release_id"])
        if current != self.manifest["sources"]:
            raise ValueError("continuation source dataset changed")
        self.pools = {axis: [(key, grouped(items)) for key, items in sorted(buckets.items())]
                      for axis, buckets in read(self.root / "pools.json").items()}
        self.replay = []
        self.weights = []
        weight = 0
        excluded = set(self.manifest["excluded_replay_groups"])
        for gid in self.corpus.group_ids:
            if gid in excluded:
                continue
            parents = self.corpus.groups[gid]
            self.replay.append([[dict(source="corpus", ref=asdict(ref)) for ref in refs]
                                for _, refs in sorted(parents.items())])
            source = next(iter(parents)).split(":", 1)[0]
            weight += 8 if source in CLASSICAL else 1
            self.weights.append(weight)
        self.validation = [e for e in read(self.tonal / "index.json")
                           if e["role"] == "development_fact"]
        self.seed = seed
        self.rng = random.Random(seed)
        self.draws = 0
        self.counts = Counter()
        self.last_draw = None

    def next_train(self):
        cycle = self.manifest["cycle"]
        axis = cycle[self.draws % len(cycle)]
        if axis == "replay":
            parents = self.replay[bisect(self.weights, self.rng.randrange(self.weights[-1]))]
            bucket = "general"
        else:
            buckets = self.pools[axis]
            bucket, groups = buckets[self.draws // len(cycle) % len(buckets)]
            _, parents = self.rng.choice(groups)
        item = self.rng.choice(self.rng.choice(parents))
        if item["source"] == "corpus":
            result = self.corpus._read(SegmentRef(**item["ref"]))
            if axis != "replay" and self.target_protocol == "joint-v2":
                result = result[0], declared_target(result[1])
        else:
            result = read_entry(self.tonal, item["entry"])
        self.draws += 1
        self.counts[axis + "/" + bucket] += 1
        self.last_draw = dict(pool=axis, bucket=bucket, group=item["ref"]["group_id"])
        return result

    def validation_rows(self, *, role=None):
        if role in (None, "replay"):
            yield from self.corpus.validation_rows()
        if self.target_protocol == "joint-v2" and role in (None, "declared"):
            for ref, row in self.corpus.validation_rows():
                if eligible_target(row):
                    try:
                        target = declared_target(row)
                    except CandidateDeferred:
                        continue
                    yield ref, target
        if role in (None, "modal"):
            for entry in self.validation:
                yield read_entry(self.tonal, entry)

    def state_dict(self):
        return dict(release_id=self.manifest["release_id"], seed=self.seed, draws=self.draws,
                    rng=self.rng.getstate(), counts=dict(self.counts), last_draw=self.last_draw)

    def load_state_dict(self, state):
        if state["release_id"] != self.manifest["release_id"] or state["seed"] != self.seed:
            raise ValueError("continuation dataset/seed mismatch")
        self.rng.setstate(state["rng"])
        self.draws = state["draws"]
        self.counts = Counter(state["counts"])
        self.last_draw = state["last_draw"]

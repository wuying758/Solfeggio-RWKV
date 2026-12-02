"""Publish checked selections without altering upstream music or split identity."""

from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from solfege.notation.events import ABCEventTokenizer
from solfege.training.pretrain.corpus import canonical, conditions
from solfege.training.pretrain.stream import CorpusStream
from solfege.training.core.schema import SegmentRef
from solfege.training.core.data import validate_row

POLICY = dict(cycle=["general"] * 4 + ["P"] * 2 + ["R"] * 2, group_cap=32)
METERS = ("2/2", "2/4", "3/2", "3/4", "3/8", "4/4", "6/8")


def rejection(row):
    label = row["label"]
    tonal = label.get("tonality", {})
    meter = label.get("meter", {})
    if any((type(label.get(k)) is not int or not 1 <= label[k] <= 5 for k in ("pitch", "rhythm"))):
        return "unknown_grade"
    if label.get("holds"):
        return "holds"
    if tonal.get("mode") not in ("major", "natural_minor") or not tonal.get("tonic"):
        return "mode"
    if tonal.get("scale_compatible") is not True:
        return "scale"
    bars = label.get("length", {}).get("target_bars")
    if type(bars) is not int or not 1 <= bars <= 32:
        return "bars"
    if meter.get("initial") not in METERS or meter.get("sequence") != [meter["initial"]]:
        return "meter"
    return None


def convert_row(ref: SegmentRef, row: dict, *, context: int = 1024) -> dict | None:
    validate_row(row, 1024)
    if any((row[k] != getattr(ref, k) for k in ("segment_id", "sample_id", "group_id", "split"))):
        raise ValueError("row identity mismatch")
    tok = ABCEventTokenizer()
    if tok.decode(row["token_ids"]) != row["training_abc"]:
        raise ValueError("source token mismatch")
    if not row["training_abc"].startswith(row["prefix"]):
        raise ValueError("source prefix mismatch")
    body = row["training_abc"][len(row["prefix"]) :]
    if rejection(row):
        return None
    cond = conditions(row["label"])
    tempo = row["label"].get("tempo", {})
    if tempo.get("status") != "numeric" or sum(row["sample_id"].encode("utf-8")) % 2:
        cond["Q"] = "*"
    prefix = "% cond:" + canonical(cond) + "\n"
    ids = tok.encode(prefix + body)
    if len(ids) > context:
        return None
    n = len(tok.encode(prefix)) - 1
    result = dict(
        row,
        conditions=cond,
        prefix=prefix,
        training_abc=prefix + body,
        token_ids=ids,
        loss_mask=[0] * n + [1] * (len(ids) - n),
        source_ref=asdict(ref),
    )
    validate_row(result, context)
    return result


def build_selection(corpus: Path, out: Path) -> dict:
    corpus = Path(corpus).resolve()
    out = Path(out).resolve()
    if out == corpus or out.is_relative_to(corpus):
        raise ValueError("selection inside immutable corpus")
    if out.exists():
        raise FileExistsError(out)
    source = CorpusStream(corpus, 0)
    out.mkdir(parents=True)
    counts = Counter()
    rejects = Counter()
    parents = set()
    groups = set()
    buckets = defaultdict(set)
    index = []
    with (out / "train.jsonl").open("xb") as f:
        for number, gid in enumerate(sorted(source.groups), 1):
            for sid, refs in sorted(source.groups[gid].items()):
                refs = sorted(
                    refs, key=lambda r: (abs(int(r.segment_id.rsplit(":", 1)[1])), r.segment_id)
                )
                _, representative = source._read(refs[0])
                reason = rejection(representative)
                if reason:
                    rejects["parent_" + reason] += 1
                    continue
                for ref in refs:
                    _, row = source._read(ref)
                    result = convert_row(ref, row)
                    if result is None:
                        rejects[rejection(row) or "context_overflow"] += 1
                        continue
                    body = (canonical(result) + "\n").encode()
                    offset = f.tell()
                    f.write(body)
                    index.append(
                        asdict(
                            SegmentRef(
                                ref.segment_id,
                                ref.sample_id,
                                gid,
                                "train",
                                "train.jsonl",
                                offset,
                                len(body),
                            )
                        )
                    )
                    parents.add(sid)
                    groups.add(gid)
                    counts["variants"] += 1
                    c = result["conditions"]
                    for k in ("P", "R", "mode"):
                        buckets[f"{k}/{c[k]}"].add(gid)
                    buckets[f"P{c['P']}/{c['mode']}"].add(gid)
                    buckets[f"R{c['R']}/{c['mode']}"].add(gid)
                    counts["numeric_Q" if c["Q"] != "*" else "unspecified_Q"] += 1
            if number % 1000 == 0:
                print(
                    canonical(
                        dict(stage="selection", groups_checked=number, variants=counts["variants"])
                    ),
                    flush=True,
                )
    if not index:
        raise ValueError("empty eligible selection; incomplete output kept")
    coverage = dict(
        groups=len(groups),
        parents=len(parents),
        variants=counts["variants"],
        q=dict(counts),
        group_buckets={k: len(v) for k, v in sorted(buckets.items())},
        rejections=dict(rejects),
        validation_rows=len(source.validation),
        scope="category groups may overlap; not independent shifted pieces",
    )
    for name, value in [("index.json", index), ("coverage.json", coverage)]:
        (out / name).write_text(canonical(value) + "\n", encoding="utf8")
    identity = dict(
        format="rwkv-condition-selection-v1",
        upstream_release=source.manifest["release_id"],
        context=1024,
        policy=POLICY,
        files=["train.jsonl", "index.json", "coverage.json"],
    )
    manifest = dict(identity, release_id=out.name)
    (out / "manifest.json").write_text(canonical(manifest) + "\n", encoding="utf8")
    return manifest


def verify_selection(selection: Path, corpus: Path, *, source=None) -> dict:
    selection = Path(selection).resolve()
    if source is None:
        source = CorpusStream(corpus, 0)
    manifest = json.loads((selection / "manifest.json").read_text(encoding="utf8"))
    if manifest.get("format") != "rwkv-condition-selection-v1":
        raise ValueError("selection identity mismatch")
    if manifest["context"] != 1024 or manifest["upstream_release"] != source.manifest["release_id"]:
        raise ValueError("selection upstream/policy mismatch")
    if not {"train.jsonl", "index.json"} <= set(manifest["files"]):
        raise ValueError("selection files mismatch")
    refs = [
        SegmentRef(**r) for r in json.loads((selection / "index.json").read_text(encoding="utf8"))
    ]
    upstream = {
        r.segment_id: r
        for group in source.groups.values()
        for parents in group.values()
        for r in parents
    }
    seen = set()
    for ref in refs:
        original = upstream.get(ref.segment_id)
        if (
            ref.split != "train"
            or original is None
            or (ref.sample_id, ref.group_id) != (original.sample_id, original.group_id)
            or (ref.segment_id in seen)
        ):
            raise ValueError("selection split/identity mismatch")
        if (
            ref.relative_path != "train.jsonl"
            or type(ref.byte_offset) is not int
            or ref.byte_offset < 0
            or (type(ref.byte_length) is not int)
            or (not 0 < ref.byte_length < 10000000)
        ):
            raise ValueError("selection range mismatch")
        seen.add(ref.segment_id)
    if not refs:
        raise ValueError("empty selection")
    return manifest


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(canonical(build_selection(a.corpus, a.out)), flush=True)

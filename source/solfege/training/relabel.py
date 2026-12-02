"""Rebuild an existing joint release under the current scorer, preserving its split and music."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
import hashlib
import json

from solfege.generation.conditions import CandidateDeferred, encode_example, training_request, validate_example
from solfege.rules.score import STANDARD
from solfege.training.core.schema import SegmentRef
from solfege.training.io import canonical, write
from solfege.training.joint_data.release import FORMAT, _index_entry, verify_release
from solfege.training.tonal.notation import musical_signature, rewrite_fact


def relabel_row(row):
    old = row["example"]
    c = old["conditions"]
    target = {k: c[k] for k in ("tonic", "mode", "ending_pitch")} if c["task"] == "scale_last_pitch" else None
    request = training_request(old["source_abc"], task=c["task"],
                               sample_id=row["sample_id"], target=target)
    example = encode_example(old["source_abc"], request=request, provenance=old["provenance"],
                             focus_evidence=old.get("focus_evidence"))
    if c["task"] == "scale_last_pitch":
        example = rewrite_fact(example)
    old_music = old["training_abc"][len(old["prefix"]):]
    new_music = example["training_abc"][len(example["prefix"]):]
    if musical_signature(old_music) != musical_signature(new_music):
        raise ValueError("relabel changed musical events: " + row["segment_id"])
    example["segment_id"] = old["segment_id"]
    example["is_original_end"] = old["is_original_end"]
    example["loss_mask"][-1] = int(old["is_original_end"])
    validate_example(example)
    return dict(row, example=example)


def _job(row):
    try:
        updated = relabel_row(row)
        transitions = {axis: f"{row['example']['conditions'][axis]}->{updated['example']['conditions'][axis]}"
                       for axis in "PR"}
        return updated, transitions, None
    except CandidateDeferred as error:
        return None, None, dict(segment_id=row["segment_id"], reason=error.reason)


def rebuild_joint(source, out, *, workers=1):
    source, out = Path(source).resolve(), Path(out).resolve()
    if workers < 1:
        raise ValueError("workers must be positive")
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("output overlaps source")
    upstream = verify_release(source)
    input_file = source / "examples.jsonl"
    before = input_file.stat()
    out.mkdir(parents=True, exist_ok=False)
    index, splits = [], {}
    roles, excluded = Counter(), Counter()
    transitions = {axis: Counter() for axis in "PR"}
    source_standards = Counter()
    digest = hashlib.sha256()
    checked = 0
    with input_file.open() as src, (out / "examples.jsonl").open("wb") as dst, \
            (out / "deferred.jsonl").open("w") as deferred, ProcessPoolExecutor(max_workers=workers) as pool:
        while lines := list(islice(src, 128)):
            rows = [json.loads(line) for line in lines]
            for row in rows:
                gid, split = row["group_id"], row["split"]
                if splits.setdefault(gid, split) != split:
                    raise ValueError("source group crosses splits: " + gid)
                provenance = row["example"]["provenance"]
                if any(provenance[k] != row[k] for k in ("sample_id", "group_id", "split")):
                    raise ValueError("source provenance mismatch: " + row["segment_id"])
                source_standards[row["example"]["source_label"]["standard"]] += 1
            for row, changed, error in pool.map(_job, rows, chunksize=8):
                checked += 1
                if error:
                    excluded[error["reason"]] += 1
                    deferred.write(canonical(error) + "\n")
                    continue
                data = (canonical(row) + "\n").encode()
                ref = SegmentRef(row["segment_id"], row["sample_id"], row["group_id"], row["split"],
                                 "examples.jsonl", dst.tell(), len(data))
                index.append(_index_entry(ref, row))
                dst.write(data)
                digest.update(data)
                roles[row["role"]] += 1
                for axis in transitions:
                    transitions[axis][changed[axis]] += 1
            if checked % 2048 == 0:
                print(canonical(dict(stage="relabel", checked=checked, admitted=len(index))), flush=True)
    after = input_file.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("source changed during rebuild")
    if not roles["train"]:
        raise ValueError("no training rows after relabel")
    write(out / "index.json", index)
    manifest = dict(format=FORMAT, release_id=digest.hexdigest()[:20], standard=STANDARD, context=1024,
                    tokenizer=dict(format="abc-events-v1", vocab_size=295),
                    files=["examples.jsonl", "index.json"], counts=dict(roles),
                    source_release=upstream["release_id"], source=str(source),
                    representation="tonal-full-target-v1")
    write(out / "manifest.json", manifest)
    report = dict(standard=STANDARD, checked=checked, admitted=len(index), excluded=dict(excluded),
                  roles=dict(roles), source_standards=dict(source_standards), groups=len(splits),
                  transitions={axis: dict(counts) for axis, counts in transitions.items()},
                  music_preserved=True, group_splits_preserved=True, training_started=False)
    write(out / "report.json", report)
    return report

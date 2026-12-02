"""Prepare a joint release with pitch-preserving modal targets and short phrases."""

from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import json

from solfege.generation.conditions import (
    CandidateDeferred, MUSIC, encode_example, training_request,
)
from solfege.notation.events import lex_abc
from solfege.notation.parser import analyze_abc, meter_capacity
from solfege.rules.score import label_score
from solfege.training.core.schema import SegmentRef
from solfege.training.joint_data.release import FORMAT, _index_entry
from solfege.training.pretrain.corpus import fingerprint
from solfege.training.tonal.notation import rewrite_fact


def short_phrases(abc):
    """Cut complete written bars; preserve notes, durations and the source key."""
    events = lex_abc(abc)
    if any(e.kind.startswith("INLINE_") or e.kind == "ENDING" for e in events):
        return
    separators = [e for e in events if e.kind == "BAR"]
    if any(e.value not in ("|", "||", "|]", "[|") for e in separators):
        return
    parsed = analyze_abc(abc)
    capacity = meter_capacity(parsed["melody"]["meter"])
    body = next(e.start for e in events if e.kind in MUSIC)
    starts = [body] + [e.end for e in separators]
    bars = [(a, e.start) for a, e in zip(starts, separators) if a < e.start]
    if len(bars) != len(parsed["bar_durations_quarters"]):
        return
    durations = [Fraction(d) for d in parsed["bar_durations_quarters"]]
    for size in (8, 4):
        for start in range(0, len(bars) - size + 1, 4):
            if any(d != capacity for d in durations[start:start + size]):
                continue
            begin, end = bars[start][0], bars[start + size - 1][1]
            notes = [n for n in parsed["notation_notes"] if begin <= n["offset"] < end]
            if not notes or notes[0]["tied_from_previous"] or notes[-1]["tie_to_next"]:
                continue
            pitches = [n["pitch"] for n in notes if n["pitch"] is not None]
            if any(abs(b - a) not in (0, 1, 2, 3, 4, 12) for a, b in zip(pitches, pitches[1:])):
                continue
            if start == 0 and size == len(bars):
                continue
            text = abc[:body] + " | ".join(abc[a:b].strip() for a, b in bars[start:start + size]) + " |]\n"
            label = label_score(text)
            if label["status"] != "classified" or label["holds"] or label["pitch"] > 2:
                continue
            check = analyze_abc(text)
            signature = lambda ns: [(n["pitch"], n["duration_quarters"], n["grace"]) for n in ns]
            if signature(notes) != signature(check["notation_notes"]):
                continue
            yield start, size, text, label, fingerprint(check)


def prepare(source, out, *, phrases_per_pair=128):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    index = []
    counts, rejected, added = Counter(), Counter(), Counter()
    coverage = defaultdict(set)
    modes = Counter()
    seen_groups, seen_phrases = set(), set()
    group_splits = {}
    phrase_rows = []
    with (source / "examples.jsonl").open(encoding="utf-8") as src, (out / "examples.jsonl").open("wb") as dst:
        def emit(row):
            ex = row["example"]
            c = ex["conditions"]
            gid, split = row["group_id"], row["split"]
            if group_splits.setdefault(gid, split) != split:
                raise ValueError("source group crosses splits: " + gid)
            data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            ref = SegmentRef(row["segment_id"], row["sample_id"], gid, split,
                             "examples.jsonl", dst.tell(), len(data))
            index.append(_index_entry(ref, row))
            dst.write(data)
            counts[row["role"]] += 1
            if row["role"] == "train":
                coverage[f"P{c['P']}R{c['R']}"].add(gid)
                modes[c["task"] + "/" + c["mode"]] += 1

        for number, line in enumerate(src, 1):
            if number % 2000 == 0:
                print(json.dumps(dict(source_rows=number, added_phrases=sum(added.values()))), flush=True)
            row = json.loads(line)
            ex = row["example"]
            if ex["conditions"]["task"] == "scale_last_pitch":
                try:
                    row["example"] = rewrite_fact(ex)
                except CandidateDeferred as error:
                    rejected[error.reason] += 1
                    continue
            emit(row)
            if row["role"] != "train" or row["pool"] != "replay" or row["group_id"] in seen_groups:
                continue
            seen_groups.add(row["group_id"])
            kept = 0
            for start, size, abc, label, signature in short_phrases(ex["source_abc"]):
                pair = f"P{label['pitch']}R{label['rhythm']}"
                if added[pair] >= phrases_per_pair or signature in seen_phrases:
                    continue
                sid = row["sample_id"] + f":phrase-{start}-{size}"
                provenance = dict(sample_id=sid, group_id=row["group_id"], split="train",
                                  source_ref=dict(parent_segment=row["segment_id"], first_bar=start,
                                                  bars=size, source_release=str(source.resolve())))
                try:
                    request = training_request(abc, task="declared", sample_id=sid)
                    example = encode_example(abc, request=request, provenance=provenance)
                except CandidateDeferred as error:
                    rejected["phrase/" + error.reason] += 1
                    continue
                phrase = dict(row, sample_id=sid, segment_id=f"adapt-phrase-{len(phrase_rows):06d}",
                              example=example)
                example["segment_id"] = phrase["segment_id"]
                phrase_rows.append(phrase)
                seen_phrases.add(signature)
                added[pair] += 1
                kept += 1
                if kept == 2:
                    break
        for row in phrase_rows:
            emit(row)
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    manifest = dict(format=FORMAT, release_id="adapt-20261030", context=1024,
                    tokenizer=dict(format="abc-events-v1", vocab_size=295),
                    files=["examples.jsonl", "index.json"], counts=dict(counts),
                    source_release=str(source.resolve()), representation="tonal-full-target-v1")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report = dict(rows=len(index), roles=dict(counts), added_phrases=dict(added),
                  excluded=dict(rejected), independent_groups_by_pair={k:len(v) for k,v in sorted(coverage.items())},
                  missing_pairs=[f"P{p}R{r}" for p in range(1,6) for r in range(1,6) if f"P{p}R{r}" not in coverage],
                  modes=dict(modes), source_groups=len(group_splits),
                  phrase_policy="4 or 8 complete bars from training groups; source pitches and durations preserved")
    (out / "preparation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

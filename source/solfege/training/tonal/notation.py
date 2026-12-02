"""Pitch-preserving target notation with explicit, auditable supervision."""

from copy import deepcopy
from fractions import Fraction
from solfege.notation.events import ABCEventTokenizer, lex_abc
from solfege.notation.parser import analyze_abc, key_signature
from solfege.generation.conditions import (
    validate_example,
    validate_request,
    condition_prefix,
    MUSIC,
    CandidateDeferred,
    _evidence,
)
from solfege.notation.tonality import ABC_SUFFIX
from solfege.training.core.data import validate_row

REPRESENTATION = "tonal-full-target-v1"


def target_key(conditions):
    c = validate_request(conditions)
    if c["task"] != "scale_last_pitch":
        raise ValueError("fact conditions required")
    if c["mode"] in ABC_SUFFIX:
        return c["tonic"] + ABC_SUFFIX[c["mode"]]
    _, _, base_signature = key_signature(c["tonic"])
    cancellations = "".join(
        (" =" + letter.lower() for letter, alter in sorted(base_signature.items()) if alter)
    )
    return c["tonic"] + " exp" + cancellations


def target_header(conditions, *, unit="1/8"):
    c = validate_request(conditions)
    if Fraction(unit) <= 0:
        raise ValueError("invalid unit")
    q = "" if c["Q"] == "*" else "Q:" + c["Q"] + "\n"
    return f"X:1\nM:{c['M']}\nL:{unit}\n{q}K:{target_key(c)}\n"


def rewrite_fact_header(row):
    """Supervise the requested fact-mode K: field without changing the melody."""
    validate_example(row)
    c = row["conditions"]
    events = lex_abc(row["source_abc"])
    key_event = next((e for e in events if e.kind == "FIELD_KEY"), None)
    if key_event is None:
        raise CandidateDeferred("tonal_missing_key")
    newline = "\r\n" if key_event.value.endswith("\r\n") else "\n"
    target = row["source_abc"][: key_event.start] + "K:" + target_key(c) + newline + row["source_abc"][key_event.end :]
    prefix = condition_prefix(c)
    text = prefix + target
    tok = ABCEventTokenizer()
    ids = tok.encode(text)
    if len(ids) > 1024:
        raise CandidateDeferred("tonal_context_overflow")
    mask = [0]
    for event in lex_abc(text):
        mask.extend([int(event.start >= len(prefix))] * (len(event.value.encode("utf-8")) + 2))
    mask.append(1)
    result = deepcopy(row)
    result.update(
        format=REPRESENTATION,
        representation=REPRESENTATION,
        target_abc=target,
        training_abc=text,
        token_ids=ids,
        loss_mask=mask,
    )
    validate_row(result, 1024)
    return result


def musical_signature(abc):
    parsed = analyze_abc(abc)
    fields = (
        "pitch",
        "written_quarters",
        "duration_quarters",
        "grace",
        "tie_to_next",
        "tied_from_previous",
        "tuplet",
    )
    events = lex_abc(abc)
    start = next((e.start for e in events if e.kind in MUSIC))
    return dict(
        notes=[{k: n.get(k) for k in fields} for n in parsed["notation_notes"]],
        bars=parsed["bar_durations_quarters"],
        pickups=parsed["section_pickups"],
        body_events=[
            (e.kind, e.value) for e in events if e.start >= start and e.kind not in ("ACCIDENTAL",)
        ],
    )


def rewrite_fact(row):
    validate_example(row)
    c = row["conditions"]
    key = target_key(c)
    abc = row["source_abc"]
    events = lex_abc(abc)
    keys = [e for e in events if e.kind in ("FIELD_KEY", "INLINE_KEY")]
    if (
        len(keys) != 1
        or keys[0].kind != "FIELD_KEY"
        or any((e.kind == "COMMENT" and e.value.startswith("% solfege-mode:") for e in events))
    ):
        raise CandidateDeferred("tonal_complex_key_or_metadata")
    parsed = analyze_abc(abc)
    _, _, signature = key_signature(key)
    by_offset = {n["offset"]: n for n in parsed["notation_notes"] if n["pitch"] is not None}
    carry = {}
    edits = []
    notes_seen = 0
    previous_note = None
    natural = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    for e in events:
        if e.kind == "FIELD_KEY":
            newline = "\r\n" if e.value.endswith("\r\n") else "\n"
            edits.append((e.start, e.end, "K:" + key + newline))
        elif e.kind == "ACCIDENTAL":
            edits.append((e.start, e.end, ""))
        elif e.kind == "BAR":
            carry.clear()
        elif e.kind == "NOTE":
            n = by_offset[e.start]
            notes_seen += 1
            letter, octave = (e.value.upper(), n["octave"])
            desired = n["pitch"] - ((octave + 1) * 12 + natural[letter])
            expected = carry.get((letter, octave), signature.get(letter, 0))
            if (
                n["tied_from_previous"]
                and previous_note is not None
                and ((previous_note["letter"], previous_note["octave"]) == (letter, octave))
            ):
                expected = desired
            if expected != desired:
                if desired not in (-2, -1, 0, 1, 2):
                    raise CandidateDeferred("tonal_accidental_range")
                mark = "=" if desired == 0 else "^" * desired if desired > 0 else "_" * -desired
                edits.append((e.start, e.start, mark))
                carry[letter, octave] = desired
            previous_note = n
    if notes_seen != len(by_offset):
        raise ValueError("note event mapping mismatch")
    target = abc
    for a, b, text in sorted(edits, reverse=True):
        target = target[:a] + text + target[b:]
    if musical_signature(abc) != musical_signature(target):
        raise ValueError("pitch or musical structure changed")
    actual, _, label, _ = _evidence(
        target,
        "scale_last_pitch",
        row["provenance"]["sample_id"],
        {k: c[k] for k in ("tonic", "mode", "ending_pitch")},
    )
    if actual != c:
        raise ValueError("target facts or grades changed")
    prefix = condition_prefix(c)
    text = prefix + target
    tok = ABCEventTokenizer()
    ids = tok.encode(text)
    if len(ids) > 1024:
        raise CandidateDeferred("tonal_context_overflow")
    mask = [0]
    for event in lex_abc(text):
        mask.extend([int(event.start >= len(prefix))] * (len(event.value.encode("utf-8")) + 2))
    mask.append(1)
    result = deepcopy(row)
    result.update(
        format=REPRESENTATION,
        representation=REPRESENTATION,
        target_abc=target,
        training_abc=text,
        token_ids=ids,
        loss_mask=mask,
        task_label=label,
        confirmed_mode=False,
        phrase_quality="unknown",
        natural_cadence="unknown",
    )
    validate_row(result, 1024)
    if tok.decode(ids) != text:
        raise ValueError("token roundtrip failed")
    return result

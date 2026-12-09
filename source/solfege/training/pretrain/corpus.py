"""Conservative notation-preserving transposition and honest condition examples."""

from collections import defaultdict
import json
import re
from solfege.notation.events import ABCEventTokenizer, lex_abc
from solfege.notation.parser import analyze_abc, key_signature, ordinary_clef
from solfege.rules.score import label_score

LETTERS = "CDEFGAB"
NATURAL = dict(zip(LETTERS, (0, 2, 4, 5, 7, 9, 11)))
ROOTS = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def canonical(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def normalize(abc):
    chunks = []
    for e in lex_abc(abc.replace("\r\n", "\n").replace("\r", "\n")):
        if e.kind == "FIELD_OTHER":
            if e.value.startswith(("I:", "U:", "P:")):
                chunks.append(e.value)
            continue
        if e.kind == "COMMENT" and (not e.value.startswith(("% solfege-mode:", "%%"))):
            if e.value.endswith("\n"):
                chunks.append("\n")
            continue
        if e.kind == "ANNOTATION":
            continue
        chunks.append(e.value)
    return "".join(chunks).strip() + "\n"


def fingerprint(parsed):
    notes = parsed["notation_notes"]
    base = next((n["pitch"] for n in notes if n["pitch"] is not None))
    events = [
        (
            None if n["pitch"] is None else n["pitch"] - base,
            n["written_quarters"],
            n["duration_quarters"],
            n["grace"],
            n["tied_from_previous"],
            n["tie_to_next"],
            n.get("tuplet"),
        )
        for n in notes
    ]
    structure = [
        (e.kind, e.value)
        for e in lex_abc(parsed["abc"])
        if e.kind in ("BAR", "ENDING", "INLINE_METER", "FIELD_METER")
    ]
    return canonical([events, structure, parsed["bar_durations_quarters"]])


def transpose(abc, shift):
    if type(shift) is not int or not -6 <= shift <= 6:
        raise ValueError("shift outside -6..6")
    original = analyze_abc(abc)
    if shift == 0:
        return abc
    events = lex_abc(abc)
    keys = [e for e in events if e.kind == "FIELD_KEY"]
    if len(keys) != 1 or any((e.kind == "INLINE_KEY" for e in events)):
        raise ValueError("key state not supported for augmentation")
    field = keys[0]
    value = field.value[2:].strip()
    if value != "none" and ordinary_clef(value):
        clef_suffix = " " + value
        mode_part = ""
    else:
        clef_suffix = ""
        match = re.match("([A-Ga-g](?:#|b)?)(.*)", value)
        if not match or any(
            (
                re.fullmatch("(?:\\^{1,2}|_{1,2}|=)[A-Ga-g]", part) or part == "exp"
                for part in match[2].split()
            )
        ):
            raise ValueError("custom key signature unsupported for augmentation")
        mode_part = match[2]
    root = original["melody"]["key"]
    if root is None:
        raise ValueError("missing tonic")
    pc = NATURAL[root[0]] + root.count("#") - root.count("b")
    target_midi = 60 + pc + shift
    new_root = ROOTS[target_midi % 12]
    octave = (
        target_midi - (NATURAL[new_root[0]] + new_root.count("#") - new_root.count("b"))
    ) // 12 - 1
    diatonic = (octave - 4) * 7 + LETTERS.index(new_root[0]) - LETTERS.index(root[0])
    new_value = new_root + mode_part + clef_suffix
    mode_meta = original["melody"]["mode"]
    _, _, signature = key_signature(new_value, mode_meta)
    replacements = {(field.start, field.end): "K:" + new_value + "\n"}
    by_offset = {n["offset"]: n for n in original["notation_notes"] if n["pitch"] is not None}
    state = {}
    for i, e in enumerate(events):
        if e.kind == "BAR":
            state = {}
        if e.kind != "NOTE":
            continue
        n = by_offset[e.start]
        step = n["octave"] * 7 + LETTERS.index(n["letter"]) + diatonic
        octv, index = divmod(step, 7)
        letter = LETTERS[index]
        midi = n["pitch"] + shift
        if not 0 <= midi <= 127:
            raise ValueError("transposition outside MIDI range")
        alter = midi - ((octv + 1) * 12 + NATURAL[letter])
        if abs(alter) > 2:
            raise ValueError("transposition requires unsupported accidental")
        acc = ""
        if alter != state.get((letter, octv), signature.get(letter, 0)):
            acc = "^" * alter if alter > 0 else "_" * -alter if alter < 0 else "="
            state[letter, octv] = alter
        name = letter.lower() if octv >= 5 else letter
        marks = "'" * max(0, octv - 5) + "," * max(0, 4 - octv)
        start = events[i - 1].start if i and events[i - 1].kind == "ACCIDENTAL" else e.start
        end = events[i + 1].end if i + 1 < len(events) and events[i + 1].kind == "OCTAVE" else e.end
        replacements[start, end] = acc + name + marks
    shifted = abc
    for (start, end), replacement in sorted(replacements.items(), reverse=True):
        shifted = shifted[:start] + replacement + shifted[end:]
    check = analyze_abc(shifted)
    a = original["notation_notes"]
    b = check["notation_notes"]
    if len(a) != len(b) or fingerprint(original) != fingerprint(check):
        raise ValueError("transposition changed written music")
    if any(
        (y["pitch"] != (None if x["pitch"] is None else x["pitch"] + shift) for x, y in zip(a, b))
    ):
        raise ValueError("transposition pitch proof failed")
    return shifted


def conditions(label):
    tonal = label.get("tonality", {})
    tempo = label.get("tempo", {})
    return dict(
        P=label.get("pitch") or "UNKNOWN",
        R=label.get("rhythm") or "UNKNOWN",
        tonic=tonal.get("tonic") or "UNKNOWN",
        mode=tonal.get("mode") or "UNKNOWN",
        key_evidence="declared" if tonal.get("tonic") else "unavailable",
        scale=tonal.get("scale_compatible"),
        B=label.get("length", {}).get("target_bars") or "UNKNOWN",
        M=label.get("meter", {}).get("initial") or "UNKNOWN",
        Q=f"{tempo['beat_unit']}={tempo['bpm']}" if tempo.get("status") == "numeric" else "UNKNOWN",
    )


def make_example(abc, *, source, source_id, group, split, shift, context=1024, drop_fields=()):
    label = label_score(abc)
    if label["status"] in ("invalid", "unsupported"):
        raise ValueError("unusable ABC: " + label.get("reason", ""))
    cond = conditions(label)
    if type(cond["B"]) is not int or not 1 <= cond["B"] <= 32:
        raise ValueError("bars outside 1..32")
    for key in drop_fields:
        if key not in ("P", "R", "tonic", "mode", "B", "M", "Q"):
            raise ValueError("unknown dropout field")
        cond[key] = "*"
    prefix = "% cond:" + canonical(cond) + "\n"
    tok = ABCEventTokenizer()
    text = prefix + abc
    ids = tok.encode(text)
    n = len(tok.encode(prefix)) - 1
    if len(ids) > context:
        raise ValueError("context overflow: no cropping allowed")
    sid = source + ":" + source_id + ":" + str(shift)
    summary = {
        k: label.get(k)
        for k in (
            "standard",
            "status",
            "pitch",
            "pitch_peak",
            "rhythm",
            "rhythm_peak",
            "holds",
            "tonality",
            "length",
            "meter",
            "tempo",
            "chromatic",
        )
    }
    return dict(
        segment_id=sid,
        sample_id=source + ":" + source_id,
        group_id=group,
        split=split,
        source=source,
        source_id=source_id,
        shift=shift,
        conditions=cond,
        label=summary,
        prefix=prefix,
        training_abc=text,
        token_ids=ids,
        loss_mask=[0] * n + [1] * (len(ids) - n),
        is_original_end=True,
        verification=dict(music=True, position=True, mask=True),
    )


def isolate(records):
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = (find(a), find(b))
        if a != b:
            parent[b] = a

    seen = {}
    for i, r in enumerate(records):
        for key in (("group", r["group"]), ("fingerprint", r["fingerprint"])):
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    clusters = defaultdict(list)
    for i, r in enumerate(records):
        clusters[find(i)].append(r)
    keep = []
    held = []
    priority = {"train": 0, "validation": 1, "test": 2}
    for members in clusters.values():
        split = max((r["split"] for r in members), key=priority.__getitem__)
        cluster = "cluster:" + min((r["sample_id"] for r in members))
        for r in members:
            copy = {**r, "cluster_id": cluster}
            (keep if r["split"] == split else held).append(copy)
    return (keep, held)

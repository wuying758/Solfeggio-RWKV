"""Difficulty given a declared key, not inferred tonal truth.

Pitch uses interval shares; rhythm uses distinct trigger beats. Peak skills
are retained separately. Grace notes contribute no metrical time. Fixed
meters are covered; changing meters are reported separately.
"""

from bisect import bisect_right
from fractions import Fraction as F
from pathlib import Path
import re
from solfege.notation.events import lex_abc
from solfege.notation.parser import analyze_abc, meter_capacity, key_signature, ordinary_clef
from solfege.notation.tonality import MODES, info

STANDARD = "dual-gradient-v0.4.1"
STANDARD_PATH = Path(__file__).resolve().with_name("standard-v0.4.1.md")
LETTERS = "CDEFGAB"
# P2-P4: share of attack intervals requiring at least this level; P5: difficult jump chains.
P_SHARE = {2: 0.20, 3: 0.15, 4: 0.05}
P_CHAINS = 3
# A rhythm level needs this many distinct trigger beats; a lone peak drops one level.
R_COUNT = 2
# Tonic-triad thirds (root-3rd, 3rd-5th) are L1; defined for the major/minor family only.
TRIAD_THIRDS = {
    "major": ({0, 4}, {4, 7}),
    "natural_minor": ({0, 3}, {3, 7}),
    "harmonic_minor": ({0, 3}, {3, 7}),
    "melodic_minor": ({0, 3}, {3, 7}),
}


def triad_third(mode, pcs, size, chrom):
    return size == 3 and chrom in (3, 4) and pcs in TRIAD_THIRDS.get(mode, ())


def software_identity():
    return {"standard": STANDARD, "tokenizer": "abc-events-v1"}


def _field(event):
    text = event.value[1:-1] if event.kind.startswith("INLINE_") else event.value.rstrip()
    return text.split(":", 1)[1].strip()


def parse_tempo(value):
    result = dict(raw=value, status="unsupported", beat_unit=None, bpm=None)
    if len(value) > 256:
        return result
    text = re.sub('"[^"\\n]*"', "", value).strip()
    if not text:
        result["status"] = "text_only"
    elif text.isdigit():
        result["status"] = "unit_unspecified"
    else:
        match = re.fullmatch("([1-9]\\d*/[1-9]\\d*)\\s*=\\s*([1-9]\\d*)", text)
        if match and len(match[1]) < 32 and (len(match[2]) < 6):
            result.update(status="numeric", beat_unit=str(F(match[1])), bpm=int(match[2]))
    return result


def _tempo(events):
    rows = [
        dict(parse_tempo(_field(e)), source_char_offset=e.start)
        for e in events
        if e.kind in ("FIELD_TEMPO", "INLINE_TEMPO")
    ]
    if not rows:
        return dict(status="missing", beat_unit=None, bpm=None, events=[])
    result = {**rows[0], "events": rows}
    if len(rows) > 1:
        result["status"] = "multiple_declarations"
    return result


def _length(parsed, meters, repeat):
    totals = [F(v) for v in parsed["bar_durations_quarters"]]
    cap = meter_capacity(meters[0]) if meters else None
    pickup = bool(totals and cap is not None and (0 < totals[0] < cap))
    numbered = len(totals) - int(pickup)
    return dict(
        status="numbered" if cap is not None and numbered else "uncovered",
        target_bars=numbered if cap is not None and numbered else None,
        written_segments=len(totals),
        pickup_quarters=str(totals[0] if pickup else F(0)),
        last_bar_quarters=str(totals[-1]) if totals else None,
        duration_quarters=str(sum(totals, F(0))),
        equivalent_bars=str(sum(totals, F(0)) / cap) if cap and len(meters) == 1 else None,
        repeat_policy="written_numbering",
        has_repeats=repeat,
        internal_pickups_uncovered=any((i != 1 for i in parsed["section_pickups"])),
    )


def _minor_check(notes, tonic):
    findings = []
    unknown = []
    attacks = [(i, n) for i, n in enumerate(notes) if not n["tied_from_previous"]]
    for at, (idx, note) in enumerate(attacks):
        if note["pitch"] is None:
            continue
        degree = (note["pitch"] - tonic) % 12
        if degree not in (8, 9, 10, 11):
            continue
        directions = []
        for step in (-1, 1):
            j = at + step
            while 0 <= j < len(attacks):
                other = attacks[j][1]["pitch"]
                if other is None:
                    break
                if other != note["pitch"]:
                    delta = note["pitch"] - other if step < 0 else other - note["pitch"]
                    directions.append(1 if delta > 0 else -1)
                    break
                j += step
        wanted = 1 if degree in (9, 11) else -1
        if not directions:
            unknown.append(idx)
        elif wanted not in directions:
            findings.append(idx)
    status = (
        "violates_policy"
        if findings
        else "underdetermined" if unknown else "compatible_with_policy"
    )
    return dict(
        status=status,
        policy="adjacent_nonrepeat_both_sides_v1",
        violations=findings,
        undetermined_notes=unknown,
        scope="teaching_policy_not_musicological_mode_confirmation",
    )


def _pitch(parsed):
    notes = parsed["notation_notes"]
    root = parsed["melody"]["key"]
    mode = parsed["melody"]["mode"]
    tonal = dict(
        tonic=root,
        mode=mode,
        source="abc_declaration",
        confirmed_mode=False,
        scale_compatible=None,
        melodic_minor_check=None,
    )
    if root is None:
        return (None, [], tonal, dict(attacks=None), ["undeclared_key"])
    tonic, allowed, _, _ = info(root, mode)
    attacks = [
        (i, n)
        for i, n in enumerate(notes)
        if n["pitch"] is not None and (not n["tied_from_previous"])
    ]
    chromatic = [i for i, n in attacks if n["pitch"] % 12 not in allowed]
    tonal["scale_compatible"] = not chromatic
    if mode == "melodic_minor":
        tonal["melodic_minor_check"] = _minor_check(notes, tonic)
    fact = dict(
        attacks=len(chromatic),
        note_indices=chromatic,
        ratio=len(chromatic) / len(attacks) if attacks else 0,
        quantity_upgrade_policy="none_defined_intervals_still_count",
    )
    offsets = MODES[mode][1]
    spelling = dict(zip(offsets, MODES[mode][2]))
    if mode == "melodic_minor":
        spelling.update(zip(MODES["natural_minor"][1], MODES["natural_minor"][2]))
    root_letter = LETTERS.index(root[0])
    steps = {}
    for idx, note in attacks:
        pc = (note["pitch"] - tonic) % 12
        if pc in spelling and (LETTERS.index(note["letter"]) - root_letter) % 7 == spelling[pc]:
            written = 7 * note["octave"] + LETTERS.index(note["letter"])
            steps[idx] = (
                (written - root_letter - spelling[pc]) // 7 * len(offsets) + list(offsets).index(pc)
                if len(offsets) == 5
                else written
            )
    counts = [0, 0, 0, 0]
    chains = 0
    evidence = []
    intervals = []
    holds = []
    for (ia, a), (ib, b) in zip(attacks, attacks[1:]):
        chrom = abs(b["pitch"] - a["pitch"])
        size = (
            abs(
                7 * (b["octave"] - a["octave"])
                + LETTERS.index(b["letter"])
                - LETTERS.index(a["letter"])
            )
            + 1
        )
        if size > 8 or chrom > 12:
            holds.append("jump_over_octave")
            continue
        adjacent = ia in steps and ib in steps and (abs(steps[ib] - steps[ia]) <= 1)
        in_scale = a["pitch"] % 12 in allowed and b["pitch"] % 12 in allowed
        pcs = {(a["pitch"] - tonic) % 12, (b["pitch"] - tonic) % 12}
        characteristic = in_scale and (
            size in (4, 5)
            and chrom == 6
            or (mode.endswith("minor") and pcs == {8, 11} and (size == 2) and (chrom == 3))
        )
        if chrom == 0 and size == 1:
            required = 1
            skill = "repeat"
        elif characteristic:
            required = 3
            skill = "characteristic_interval"
        elif adjacent and (len(offsets) == 5 or (size == 2 and chrom in (1, 2))):
            required = 1
            skill = "adjacent_degree"
        elif triad_third(mode, pcs, size, chrom):
            required = 1
            skill = "tonic_triad_third"
        elif size == 3 and chrom in (3, 4) or (size == 8 and chrom == 12):
            required = 2
            skill = "pure_octave" if size == 8 else "ordinary_third"
        elif size == 4 and chrom == 5 or (size == 5 and chrom == 7):
            required = 3
            skill = "pure_fourth_fifth"
        elif size in (6, 7):
            required = 4
            skill = "sixth_seventh"
        else:
            required = 4
            skill = "other_augmented_diminished_interval"
        counts[required - 1] += 1
        evidence.append(dict(axis="pitch", skill=skill, required=required, note_indices=[ia, ib]))
        interrupted = any((n["pitch"] is None for n in notes[ia + 1 : ib]))
        intervals.append(dict(a=ia, b=ib, size=size, interrupted=interrupted))
    for a, b in zip(intervals, intervals[1:]):
        if (
            a["b"] == b["a"]
            and (not (a["interrupted"] or b["interrupted"]))
            and (min(a["size"], b["size"]) >= 4)
            and (a["size"] in (6, 7) or b["size"] in (6, 7))
        ):
            chains += 1
            evidence.append(
                dict(
                    axis="pitch",
                    skill="difficult_jump_chain",
                    required=5,
                    note_indices=[a["a"], a["b"], b["b"]],
                )
            )
    total = sum(counts)
    rank = max(
        [1] + [level for level in (2, 3, 4) if total and sum(counts[level - 1 :]) / total >= P_SHARE[level]]
    )
    if chains >= P_CHAINS:
        rank = 5
    if mode == "melodic_minor":
        used = {(n["pitch"] - tonic) % 12 for _, n in attacks}
        if {8, 9} <= used or {10, 11} <= used:
            rank = max(rank, 3)
            evidence.append(
                dict(
                    axis="pitch",
                    skill="melodic_minor_form_switch",
                    required=3,
                    note_indices=[
                        i for i, n in attacks if (n["pitch"] - tonic) % 12 in (8, 9, 10, 11)
                    ],
                )
            )
    peak = max([1] + [e["required"] for e in evidence])
    if total:
        evidence.append(
            dict(
                axis="pitch",
                skill="interval_profile",
                required=rank,
                counts=counts,
                difficult_chains=chains,
                peak=peak,
                note_indices=[],
            )
        )
    elif attacks:
        evidence.append(
            dict(axis="pitch", skill="single_pitch", required=1, note_indices=[attacks[0][0]])
        )
    return (None if holds else rank, evidence, tonal, fact, holds)


def _meter_groups(meter):
    match = re.fullmatch("\\(?([0-9]+(?:\\+[0-9]+)*)\\)?/(2|4|8|16)", meter)
    if not match:
        return None
    parts = [int(x) for x in match[1].split("+")]
    denominator = int(match[2])
    if len(parts) > 1:
        if denominator not in (8, 16) or not all((p in (2, 3) for p in parts)):
            return None
        return [(F(4 * p, denominator), 3 if p == 3 else 2) for p in parts]
    n = parts[0]
    if (n, denominator) == (3, 8):
        return [(F(3, 2), 3)]
    if n in (6, 9, 12) and denominator in (8, 16):
        return [(F(12, denominator), 3)] * (n // 3)
    if n in (2, 3, 4):
        return [(F(4, denominator), 2)] * n
    return None


def _rhythm(parsed, meters, length):
    if len(meters) != 1:
        return (None, [], ["meter_change_uncovered"])
    groups = _meter_groups(meters[0])
    if not groups:
        return (None, [], ["meter_grouping_unresolved"])
    if length["internal_pickups_uncovered"]:
        return (None, [], ["internal_pickup_uncovered"])
    cap = sum((b for b, _ in groups), F(0))
    ends = [F(0)]
    for b, _ in groups:
        ends.append(ends[-1] + b)

    def position(t):
        bar = int(t // cap)
        local = t - bar * cap
        group = bisect_right(ends, local) - 1
        return (
            bar * len(groups) + group,
            bar * cap + ends[group],
            groups[group][0],
            groups[group][1],
        )

    def strength(t):
        idx, start, beat, family = position(t)
        x = (t - start) / beat
        if t % cap == 0:
            return 4
        if x == 0:
            return 3 if len(groups) == 4 and idx % 4 == 2 else 2
        return 1 if x in ((F(1, 3), F(2, 3)) if family == 3 else (F(1, 2),)) else 0

    floor = 4 if len({g[0] for g in groups}) > 1 else 1
    evidence = []
    if floor == 4:
        evidence.append(
            dict(axis="rhythm", skill="asymmetric_grouping", required=4, beats=[], note_indices=[])
        )
    holds = []
    artificial_grids = {}

    def grid_unit(t):
        idx, start, beat, family = position(t)
        if family == 2 and beat > 1:
            return (idx, int((t - start) / beat * 2))
        return (idx, 0)

    timeline = []
    tuplets = []
    group = None
    time = cap - F(length["pickup_quarters"]) if F(length["pickup_quarters"]) else F(0)
    if F(length["pickup_quarters"]) and time != position(time)[1]:
        evidence.append(
            dict(axis="rhythm", skill="partial_beat_pickup", required=2,
                 beats=[position(time)[0]], note_indices=[])
        )
    for idx, n in enumerate(parsed["notation_notes"]):
        if n["grace"]:
            evidence.append(
                dict(axis="rhythm", skill="grace", required=3,
                     beats=[position(time)[0]], note_indices=[idx])
            )
            continue
        duration = F(n["duration_quarters"])
        beat_idx, start, beat, family = position(time)
        q = duration / beat
        tuplet = n["tuplet"]
        if tuplet:
            expected = (2, 3) if family == 3 else (3, 2)
            if (tuplet["p"], tuplet["q"]) != expected or tuplet["r"] != tuplet["p"]:
                holds.append("tuplet_ratio_uncovered")
                time += duration
                continue
            if tuplet["remaining"] == tuplet["r"]:
                group = dict(start=time, beat=beat, notes=[], indices=[], durations=[])
                tuplets.append(group)
            if group is None:
                holds.append("tuplet_group_uncovered")
                time += duration
                continue
            group["notes"].append(n)
            group["indices"].append(idx)
            group["durations"].append(duration)
            artificial_grids.setdefault(grid_unit(time), []).append(idx)
            if tuplet["remaining"] == 1:
                group = None
        else:
            if family == 3:
                deep, allowed = 6, (1, 2, 3, 6)
            elif beat == 1:
                deep, allowed = 4, (1, 2, 4)
            else:
                deep, allowed = 8, (1, 2, 4, 8)
            if q.denominator not in allowed:
                holds.append("subdivision_uncovered")
            if not n["tied_from_previous"] and (
                q.denominator == deep
                or (family == 3 and q.denominator == 2)
                or (family == 2 and q.denominator == 2 and q.numerator != 1)
                or (n["pitch"] is None and q.denominator != 1)
            ):
                evidence.append(
                    dict(axis="rhythm", skill="ordinary_subdivision", required=2,
                         beats=[beat_idx], note_indices=[idx])
                )
        if n["tied_from_previous"]:
            if not timeline or timeline[-1]["pitch"] != n["pitch"]:
                holds.append("tie_timeline_uncovered")
            else:
                timeline[-1]["end"] += duration
                timeline[-1]["indices"].append(idx)
                if tuplet or timeline[-1]["tuplet"]:
                    holds.append("tuplet_tie_uncovered")
        else:
            timeline.append(
                dict(
                    start=time,
                    end=time + duration,
                    pitch=n["pitch"],
                    indices=[idx],
                    tuplet=bool(tuplet),
                )
            )
        time += duration
    # A native grid needs an internal boundary between two ordinary events.
    # A lone ordinary event next to a tuplet provides no subdivision evidence.
    # Work after tie merging: notation fragments of a sustain are not attacks.
    native_grids = {}
    for left, right in zip(timeline, timeline[1:]):
        if left["tuplet"] or right["tuplet"]:
            continue
        unit = grid_unit(left["start"])
        if unit != grid_unit(right["start"]):
            continue
        _, start, beat, family = position(left["start"])
        width = beat / 2 if family == 2 and beat > 1 else beat
        start += unit[1] * width
        if right["end"] > start + width:
            continue
        boundary = (right["start"] - start) / width
        # Binary half/quarter/eighth boundaries; native compound thirds/sixths.
        denominators = (2, 4, 8) if family == 2 else (3, 6)
        if boundary.denominator in denominators:
            native_grids.setdefault(unit, set()).update(left["indices"] + right["indices"])
    mixed = sorted(artificial_grids.keys() & native_grids.keys())
    for unit in mixed:
        indices = sorted(set(artificial_grids[unit]) | native_grids[unit])
        evidence.append(
            dict(
                axis="rhythm", skill="same_beat_incompatible_grids", required=5,
                beats=[unit[0]], analysis_unit=list(unit), note_indices=indices,
                ordinary_note_indices=sorted(native_grids[unit]),
                tuplet_note_indices=artificial_grids[unit],
            )
        )
    for g in tuplets:
        span = sum(g["durations"], F(0)) / g["beat"]
        regular = len(set(g["durations"])) == 1 and all(
            (n["pitch"] is not None for n in g["notes"])
        )
        _, start, beat, family = position(g["start"])
        x = (g["start"] - start) / beat
        on_grid = x == 0 or (family == 2 and x == F(1, 2)) or (
            family == 3 and x in (F(1, 3), F(2, 3))
        )
        if regular and on_grid and span in (1, 2, F(1, 2)):
            required = 3
            skill = "uniform_artificial_tuplet"
        elif not regular:
            required = 4
            skill = "irregular_or_rest_tuplet"
        elif any(
            (
                position(g["start"])[0]
                <= b
                <= position(g["start"] + sum(g["durations"], F(0)) - F(1, 1000000))[0]
                for b in (m[0] for m in mixed)
            )
        ):
            required = 5
            skill = "same_beat_incompatible_grids"
        else:
            holds.append("partial_beat_tuplet_uncovered")
            continue
        beats = (
            sorted({m[0] for m in mixed
                    if position(g["start"])[0] <= m[0]
                    <= position(g["start"] + sum(g["durations"], F(0)) - F(1, 1000000))[0]})
            if required == 5 else [position(g["start"])[0]]
        )
        evidence.append(
            dict(axis="rhythm", skill=skill, required=required,
                 beats=beats, note_indices=g["indices"])
        )
    sync_beats = []
    for note in timeline:
        if note["pitch"] is None or note["tuplet"]:
            continue
        a, b = (note["start"], note["end"])
        first = position(a)[0]
        last = position(b)[0]
        crossed = []
        for beat_idx in range(first, last + 1):
            bar, which = divmod(beat_idx, len(groups))
            beat, family = groups[which]
            start = bar * cap + ends[which]
            cells = 6 if family == 3 else 4
            crossed.extend(
                (
                    start + beat * F(k, cells)
                    for k in range(cells)
                    if a < start + beat * F(k, cells) < b
                    and strength(start + beat * F(k, cells)) > strength(a)
                )
            )
        if crossed:
            sync_beats.append(first)
            crossbar = any((t % cap == 0 for t in crossed))
            boundaries = sum(
                (
                    a < divmod(idx, len(groups))[0] * cap + ends[divmod(idx, len(groups))[1]] < b
                    for idx in range(first + 1, last + 1)
                )
            )
            required = 4 if crossbar or boundaries >= 2 else 3
            evidence.append(
                dict(
                    axis="rhythm",
                    skill="crossbar_weak_tie" if crossbar else "syncopation",
                    required=required,
                    beats=[first],
                    note_indices=note["indices"],
                )
            )
    unique = sorted(set(sync_beats))
    consecutive = [b for a, b in zip(unique, unique[1:]) if b == a + 1]
    if consecutive:
        evidence.append(
            dict(
                axis="rhythm",
                skill="consecutive_syncopation",
                required=4,
                beats=consecutive,
                note_indices=[],
            )
        )
    # Overlapping skills share one count; a tied sustain is counted at its original onset.
    beat_levels = {}
    for item in evidence:
        for idx in item["beats"]:
            beat_levels[idx] = max(beat_levels.get(idx, 1), item["required"])
    counts = {level: sum(v == level for v in beat_levels.values()) for level in (2, 3, 4, 5)}
    peak = max([floor] + [e["required"] for e in evidence])
    rank = max(
        [floor, peak - 1]
        + [level for level in counts
           if sum(n for required, n in counts.items() if required >= level) >= R_COUNT]
    )
    if not evidence:
        evidence = [dict(axis="rhythm", skill="ordinary_grid", required=1, beats=[], note_indices=[])]
    first_time = cap - F(length["pickup_quarters"]) if F(length["pickup_quarters"]) else F(0)
    end_idx, end_start, _, _ = position(time)
    analyzed_beats = end_idx - position(first_time)[0] + int(time > end_start)
    trigger_counts = {level: sum(v >= level for v in beat_levels.values()) for level in counts}
    longest_runs = {}
    for level in counts:
        run = longest = 0
        previous = None
        for idx in sorted(b for b, value in beat_levels.items() if value >= level):
            run = run + 1 if previous is not None and idx == previous + 1 else 1
            longest = max(longest, run)
            previous = idx
        longest_runs[level] = longest
    evidence.append(
        dict(axis="rhythm", skill="rhythm_profile", required=rank, counts=counts,
             peak=peak, floor=floor, threshold=R_COUNT, note_indices=[],
             analyzed_beats=analyzed_beats, trigger_counts=trigger_counts,
             trigger_density={level: n / analyzed_beats if analyzed_beats else 0.0
                              for level, n in trigger_counts.items()},
             longest_runs=longest_runs)
    )
    return (None if holds else rank, evidence, holds)


def label_score(abc):
    result = dict(
        standard=STANDARD,
        semantics="rule_grade_given_declared_key",
        status="uncovered",
        pitch=None,
        pitch_peak=None,
        rhythm=None,
        rhythm_peak=None,
        level=None,
        evidence=[],
        holds=[],
        teacher_accepted=False,
        joint_condition_candidate=False,
        joint_condition_semantics="given_declared_key_not_confirmed_mode",
    )
    try:
        events = lex_abc(abc)
        parsed = analyze_abc(abc)
    except (ValueError, TypeError, OverflowError) as exc:
        message = str(exc)
        unsupported = any(
            (
                s in message.lower()
                for s in (
                    "unsupported",
                    "not supported",
                    "outside single-melody",
                    "not yet interpreted",
                )
            )
        )
        result.update(status="unsupported" if unsupported else "invalid", reason=message)
        return result
    meters = []
    for e in events:
        if e.kind in ("FIELD_METER", "INLINE_METER"):
            value = {"C": "4/4", "C|": "2/2"}.get(_field(e), _field(e))
            if not meters or meters[-1] != value:
                meters.append(value)
    if not meters:
        meters = ["none"]
    repeat = any((e.kind == "ENDING" or (e.kind == "BAR" and ":" in e.value) for e in events))
    length = _length(parsed, meters, repeat)
    tempo = _tempo(events)
    p, pe, tonal, chromatic, pholds = _pitch(parsed)
    r, revidence, rholds = _rhythm(parsed, meters, length)
    keys = []
    mode_metadata = next(
        (
            _field(e)
            for e in events
            if e.kind == "COMMENT" and e.value.startswith("% solfege-mode:")
        ),
        None,
    )
    for e in events:
        if e.kind in ("FIELD_KEY", "INLINE_KEY") and (not ordinary_clef(_field(e))):
            root, mode, signature = key_signature(_field(e), mode_metadata)
            identity = (root, mode, tuple(sorted(signature.items())))
            if not keys or keys[-1] != identity:
                keys.append(identity)
    holds = pholds + rholds
    if len(keys) > 1:
        p = None
        holds.append("key_change_uncovered")
        tonal["scale_compatible"] = None
    if any(
        (
            e.kind == "DECORATION"
            and e.value
            in ("~", "!trill!", "!mordent!", "!lowermordent!", "!uppermordent!", "!turn!", "!roll!")
            for e in events
        )
    ):
        holds.append("unexpanded_ornament")
    result.update(
        pitch=p,
        pitch_peak=next((e["peak"] for e in pe if e["skill"] == "interval_profile"), p),
        rhythm=r,
        rhythm_peak=next((e["peak"] for e in revidence if e["skill"] == "rhythm_profile"), r),
        level=max(p, r) if p is not None and r is not None else None,
        status="classified" if p is not None and r is not None else "uncovered",
        evidence=pe + revidence,
        holds=sorted(set(holds)),
        tonality=tonal,
        chromatic=chromatic,
        length=length,
        meter=dict(initial=meters[0], sequence=meters),
        tempo=tempo,
    )
    totals = [F(v) for v in parsed["bar_durations_quarters"]]
    boundaries = []
    t = F(0)
    for v in totals:
        t += v
        boundaries.append(t)
    t = F(0)
    locations = {}
    pickup = F(length["pickup_quarters"]) > 0
    for i, n in enumerate(parsed["notation_notes"]):
        bar = min(bisect_right(boundaries, t), len(totals) - 1)
        locations[i] = dict(
            note_index=i,
            bar=bar + 1 - int(pickup),
            onset_quarters=str(t),
            source_char_offset=n["offset"],
        )
        t += F(n["duration_quarters"])
    for item in result["evidence"]:
        item["locations"] = [locations[i] for i in item.get("note_indices", [])]
    check = tonal["melodic_minor_check"]
    result["joint_condition_candidate"] = bool(
        result["status"] == "classified"
        and (not holds)
        and (tonal["scale_compatible"] is True)
        and (check is None or check["status"] == "compatible_with_policy")
        and (tempo["status"] == "numeric")
        and (length["target_bars"] is not None)
        and (1 <= length["target_bars"] <= 32)
    )
    return result

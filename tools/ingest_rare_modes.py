#!/usr/bin/env python3
"""Ingest authentic rare church-mode and Chinese-mode melodies into unified-v041.

Two targeted, zero-manual-edit sources (strictly deduplicated by fingerprint):
  1. Renaissance church modes (`jrp` & `project_1520s` in uncovered.jsonl):
     - Scales mensural whole-note meters (`2/1, 3/1, 4/1 -> /2`, `6/2, 9/2 -> /4`, `6/1 -> /8`)
       so meter grouping aligns with `dual-gradient-v0.4.1` without altering relative rhythm.
     - Admits <=32-bar clean pieces directly and extracts verified 16/8-bar non-rest phrases
       from longer mass/motet movements (sharing parent `group_id` for split isolation).
  2. Chinese folk songs (`data/raw/chinese-folk-songs-omr` `.musicxml`):
     - Repairs single-note self-tie OMR artifacts and retains strictly those scores whose
       interior measures have identical duration matching a standard meter (`2/4, 3/4, 4/4, 3/8`).
     - Rewrites measure-1 `<time>` cleanly, strips per-measure redundant `<time>`, converts
       via `data/tools/xml2abc.py`, and admits hold-free `classified` melodies.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr
from fractions import Fraction
import io
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
WQ_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(WQ_ROOT / "data/tools"))

from solfege.notation.events import lex_abc
from solfege.notation.parser import analyze_abc, meter_capacity
from solfege.rules.score import label_score
from solfege.training.pretrain.corpus import canonical, normalize
from unify_corpus import SummaryState, _process_item, _strip_dollar_linebreaks

CAP_TO_METER = {
    1.5: ("3", "8"),
    2.0: ("2", "4"),
    3.0: ("3", "4"),
    4.0: ("4", "4"),
}
MENSURAL_SCALE = {
    "2/1": 2,
    "3/1": 2,
    "4/1": 2,
    "6/2": 4,
    "9/2": 4,
    "6/1": 8,
    "4/2": 1,
}
MUSIC_KINDS = {
    "NOTE",
    "REST",
    "ACCIDENTAL",
    "OCTAVE",
    "LENGTH",
    "TUPLET",
    "TIE",
    "SLUR_START",
    "SLUR_END",
    "BROKEN_RHYTHM",
    "DECORATION",
    "GRACE_START",
    "GRACE_END",
}
_XML2ABC = None
_XML2ABC_OPTS = SimpleNamespace(
    u=False,
    m=0,
    c=0,
    d=0,
    n=0,
    b=0,
    o="",
    v=0,
    x=True,
    p=[],
    j=False,
    t=False,
    s=False,
    v1=False,
    ped=True,
    stm=False,
)


def _load_xml2abc():
    global _XML2ABC
    if _XML2ABC is None:
        import xml2abc

        _XML2ABC = xml2abc
    return _XML2ABC


def _note_sig(notes: list[dict]) -> list[tuple]:
    return [(n["pitch"], n["duration_quarters"], n["grace"]) for n in notes]


def _clean_xml2abc_text(raw_abc: str) -> str:
    lines = []
    for ln in raw_abc.splitlines():
        s = re.sub(r"%.*$", "", ln.strip()).strip()
        if not s or s.startswith(("w:", "W:", "V:", "I:", "%%")):
            continue
        s = re.sub(r'"[^"]*"', "", s)
        lines.append(_strip_dollar_linebreaks(s))
    return "\n".join(lines)


def _process_omr_xml(job: tuple[str, str]) -> tuple:
    rel_path, abs_path = job
    try:
        tree = ET.parse(abs_path)
        root = tree.getroot()
    except Exception as exc:
        return ("omr_skip", f"xml_parse:{type(exc).__name__}", [])

    # Strip corrupted OMR single-note self-ties (<tie start/><tie stop/> on the same note).
    for note in root.findall(".//note"):
        ties = note.findall("tie")
        types = {t.attrib.get("type") for t in ties}
        if {"start", "stop"} <= types:
            for t in ties:
                note.remove(t)
            for notations in note.findall("notations"):
                for td_el in notations.findall("tied"):
                    notations.remove(td_el)

    parts = root.findall(".//part")
    if len(parts) != 1:
        return ("omr_skip", "multi_part", [])
    measures = parts[0].findall("measure")
    if len(measures) < 4:
        return ("omr_skip", "too_few_bars", [])

    divs = 1
    durs = []
    for m in measures:
        attrs = m.find("attributes")
        if attrs is not None:
            d_el = attrs.find("divisions")
            if d_el is not None and d_el.text:
                try:
                    divs = max(1, int(d_el.text))
                except ValueError:
                    return ("omr_skip", "bad_divisions", [])
        cd = 0.0
        for ch in m:
            if ch.tag == "note" and ch.find("chord") is None and ch.find("grace") is None:
                d_txt = ch.findtext("duration")
                if d_txt:
                    cd += int(d_txt) / divs
            elif ch.tag == "backup":
                d_txt = ch.findtext("duration")
                if d_txt:
                    cd -= int(d_txt) / divs
            elif ch.tag == "forward":
                d_txt = ch.findtext("duration")
                if d_txt:
                    cd += int(d_txt) / divs
        durs.append(round(cd, 4))

    inner = durs[1:-1]
    if not inner or len(set(inner)) != 1 or inner[0] not in CAP_TO_METER:
        return ("omr_skip", "non_uniform_bars", [])

    cap = inner[0]
    if not (0 < durs[0] <= cap and 0 < durs[-1] <= cap):
        return ("omr_skip", "invalid_boundary_bar", [])
    if not (all(d == cap for d in durs) or round(durs[0] + durs[-1], 4) == cap or durs[-1] == cap):
        return ("omr_skip", "invalid_pickup", [])

    beats, btype = CAP_TO_METER[cap]
    for idx, m in enumerate(measures):
        if idx == 0:
            attrs = m.find("attributes")
            if attrs is None:
                attrs = ET.Element("attributes")
                m.insert(0, attrs)
            t_el = attrs.find("time")
            if t_el is None:
                t_el = ET.SubElement(attrs, "time")
            b_el = t_el.find("beats")
            if b_el is None:
                b_el = ET.SubElement(t_el, "beats")
            bt_el = t_el.find("beat-type")
            if bt_el is None:
                bt_el = ET.SubElement(t_el, "beat-type")
            b_el.text = beats
            bt_el.text = btype
        else:
            for attrs in m.findall("attributes"):
                for t_el in attrs.findall("time"):
                    attrs.remove(t_el)

    xml2abc = _load_xml2abc()
    buf = io.StringIO()
    err_buf = io.StringIO()
    try:
        xml_bytes = ET.tostring(root, encoding="utf-8")
        xml2abc.abcOut = xml2abc.ABCoutput("in.abc", "", 0, _XML2ABC_OPTS)
        xml2abc.abcOut.outfile = buf
        with redirect_stderr(err_buf):
            xml2abc.Parser(_XML2ABC_OPTS).parse(io.BytesIO(xml_bytes))
    except Exception as exc:
        return ("omr_skip", f"xml2abc:{type(exc).__name__}", [])

    cleaned = _clean_xml2abc_text(buf.getvalue())
    if not cleaned:
        return ("omr_skip", "empty_abc", [])

    sid = f"raw/{rel_path[:-9] if rel_path.endswith('.musicxml') else rel_path}"
    res = _process_item(("rare_mode_omr", "chinese_folk_omr", sid, f"chinese_folk_omr:{sid}", "candidate", True, cleaned, None))
    if res[0] == "reject":
        return ("omr_reject", res[3], [])
    rec = res[3]
    if res[0] != "classified" or rec["label"]["holds"]:
        return ("omr_skip", "uncovered_or_holds", [])
    return ("omr_ok", "ok", [rec])


def _scale_mensural_abc(txt: str, fac: int) -> str:
    if fac == 1:
        return txt
    out = []
    saw_l = False
    for line in txt.splitlines():
        if line.startswith("L:"):
            saw_l = True
            fr = Fraction(line[2:].strip()) / fac
            out.append(f"L:{fr.numerator}/{fr.denominator}")
        elif line.startswith("M:"):
            m = re.fullmatch(r"(\d+)/(\d+)", line[2:].strip())
            out.append(f"M:{m.group(1)}/{int(m.group(2)) * fac}" if m else line)
        else:
            line = re.sub(
                r"\[L:(\d+/\d+)\]",
                lambda mm: f"[L:{(Fraction(mm.group(1)) / fac).numerator}/{(Fraction(mm.group(1)) / fac).denominator}]",
                line,
            )
            line = re.sub(
                r"\[M:(\d+)/(\d+)\]",
                lambda mm: f"[M:{mm.group(1)}/{int(mm.group(2)) * fac}]",
                line,
            )
            out.append(line)
    abc = "\n".join(out) + "\n"
    if not saw_l:
        fr = Fraction(1, 8 * fac)
        abc = re.sub(r"(^M:[^\n]*\n)", rf"\1L:{fr.numerator}/{fr.denominator}\n", abc, count=1, flags=re.M)
    return abc


def _extract_bar_spans(scaled: str, events: list, body: int) -> list[tuple[int, int] | None]:
    """Match parser.py's non-empty bar emission and ZX multi-measure rest expansion 1:1."""
    bars: list[tuple[int, int] | None] = []
    bar_start: int | None = None
    has_music = False
    idx = 0
    while idx < len(events):
        e = events[idx]
        if e.start < body:
            idx += 1
            continue
        if e.kind in ("NOTE", "REST"):
            if e.value in "ZX":
                cnt = (
                    int(events[idx + 1].value)
                    if idx + 1 < len(events)
                    and events[idx + 1].kind == "LENGTH"
                    and events[idx + 1].value.isdigit()
                    else 1
                )
                bars.extend([None] * cnt)
                bar_start = None
                has_music = False
                idx += 1
                continue
            if bar_start is None:
                bar_start = e.start
            has_music = True
        elif e.kind in MUSIC_KINDS and bar_start is None:
            bar_start = e.start
        elif e.kind == "BAR":
            if has_music and bar_start is not None:
                bars.append((bar_start, e.start))
            bar_start = None
            has_music = False
        idx += 1
    if has_music and bar_start is not None:
        bars.append((bar_start, len(scaled)))
    return bars


HEADER_KINDS = (
    "FIELD_METER",
    "INLINE_METER",
    "FIELD_KEY",
    "INLINE_KEY",
    "FIELD_UNIT",
    "INLINE_UNIT",
    "FIELD_TEMPO",
    "INLINE_TEMPO",
)


def compute_bar_state(abc: str, events: list, body: int, bars: list[tuple[int, int] | None]) -> tuple[list[dict | None], list[bool], list[bool]]:
    """Compute active header per bar, per-bar bad flags, and inter-bar separator bad flags."""
    cur: dict[str, str] = {}
    for ln in abc[:body].splitlines():
        if ":" in ln[:2] and ln[0] in "MLKQ":
            cur[ln[0]] = ln[2:].strip()
    ev_idx = 0
    while ev_idx < len(events) and events[ev_idx].start < body:
        ev_idx += 1
    bar_hdr: list[dict | None] = []
    bar_bad: list[bool] = []
    sep_bad: list[bool] = []

    def _is_disallowed(ev) -> bool:
        return (
            ev.kind.startswith("INLINE_")
            or ev.kind == "ENDING"
            or (ev.kind == "BAR" and (":" in ev.value or ev.value not in ("|", "||", "|]", "[|")))
        )

    def _update_cur(ev) -> None:
        if ev.kind in HEADER_KINDS:
            v = ev.value.strip("[]\r\n ")
            cur[v[0]] = v[2:].strip()

    for idx, span in enumerate(bars):
        if span is None:
            bar_hdr.append(None)
            bar_bad.append(True)
            sep_bad.append(True)
            continue
        s0, e0 = span
        prev_sep_bad = False
        while ev_idx < len(events) and events[ev_idx].start < s0:
            if _is_disallowed(events[ev_idx]):
                prev_sep_bad = True
            _update_cur(events[ev_idx])
            ev_idx += 1
        if idx > 0 and prev_sep_bad:
            sep_bad[-1] = True
        bar_hdr.append(dict(cur))
        bad = False
        while ev_idx < len(events) and events[ev_idx].start < e0:
            if _is_disallowed(events[ev_idx]):
                bad = True
            _update_cur(events[ev_idx])
            ev_idx += 1
        bar_bad.append(bad)
        sep_bad.append(False)
    return bar_hdr, bar_bad, sep_bad


def verify_bar_slice(
    abc: str,
    bars: list[tuple[int, int] | None],
    durs: list[Fraction],
    bar_notes_list: list[list[dict]],
    hdr0: dict[str, str],
    start: int,
    size: int,
    *,
    default_meter: str = "4/4",
) -> str | None:
    """Build normalized slice ABC if bar durations, tie boundaries, and parsed notes match 1:1."""
    cap = meter_capacity(hdr0.get("M", "none"))
    if not cap or any(d != cap for d in durs[start : start + size]):
        return None
    slice_notes = [n for k in range(start, start + size) for n in bar_notes_list[k]]
    if not slice_notes or slice_notes[0]["tied_from_previous"] or slice_notes[-1]["tie_to_next"]:
        return None
    l_ln = f"L:{hdr0['L']}\n" if hdr0.get("L") else ""
    q_ln = f"Q:{hdr0['Q']}\n" if hdr0.get("Q") else ""
    hdr = f"{l_ln}M:{hdr0.get('M', default_meter)}\n{q_ln}K:{hdr0.get('K', 'C')}\n"
    cand = hdr + " | ".join(abc[bars[k][0] : bars[k][1]].strip() for k in range(start, start + size)) + " |]\n"
    try:
        cand_n = normalize(cand)
        cand_parsed = analyze_abc(cand_n)
    except Exception:
        return None
    if _note_sig(slice_notes) != _note_sig(cand_parsed["notation_notes"]):
        return None
    return cand_n


def _process_jrp_item(job: tuple[str, str, str, str, str, int]) -> tuple:
    source, source_id, group_id, split, abc_raw, fac = job
    try:
        scaled = normalize(_scale_mensural_abc(abc_raw, fac))
        lbl = label_score(scaled)
        parsed = analyze_abc(scaled)
    except Exception as exc:
        return ("jrp_skip", f"parse:{type(exc).__name__}", [])

    notes_all = parsed["notation_notes"]
    tbars = (lbl.get("length") or {}).get("target_bars")
    if lbl["status"] == "classified" and not lbl["holds"] and tbars and 1 <= tbars <= 32:
        pitched = [n for n in notes_all if n["pitch"] is not None]
        if len(pitched) >= tbars * 1.5:
            res = _process_item(("rare_mode_jrp", source, f"{source_id}:x{fac}", group_id, split, True, scaled, None))
            if res[0] == "classified" and (res[3].get("token_len") or 9999) <= 1024:
                return ("jrp_ok", "whole", [res[3]])

    events = lex_abc(scaled)
    body = next((e.start for e in events if e.kind in MUSIC_KINDS), None)
    if body is None:
        return ("jrp_skip", "no_body", [])
    bars = _extract_bar_spans(scaled, events, body)
    if len(bars) != len(parsed["bar_durations_quarters"]):
        return ("jrp_skip", "bar_count_mismatch", [])

    durs = [Fraction(d) for d in parsed["bar_durations_quarters"]]
    bar_notes_list = [
        [n for n in notes_all if span is not None and span[0] <= n["offset"] < span[1]]
        for span in bars
    ]
    bar_has_pitch = [any(n["pitch"] is not None for n in bns) for bns in bar_notes_list]
    bar_hdr, bar_bad, sep_bad = compute_bar_state(scaled, events, body, bars)

    accepted = []
    i = 0
    while i <= len(bars) - 8:
        if not bar_has_pitch[i] or bar_notes_list[i][0]["tied_from_previous"]:
            i += 1
            continue
        picked = False
        for size in (16, 8):
            if i + size > len(bars) or not bar_has_pitch[i + size - 1]:
                continue
            if any(bars[k] is None or bar_bad[k] for k in range(i, i + size)) or any(sep_bad[k] for k in range(i, i + size - 1)):
                continue
            silent_bars = sum(1 for k in range(i, i + size) if not bar_has_pitch[k])
            if silent_bars > (2 if size == 16 else 1):
                continue
            slice_notes = [n for k in range(i, i + size) for n in bar_notes_list[k]]
            pitched = [n for n in slice_notes if n["pitch"] is not None]
            if len(pitched) < size * 1.5:
                continue
            cand_n = verify_bar_slice(
                scaled, bars, durs, bar_notes_list, bar_hdr[i], i, size,
                default_meter="2/2",
            )
            if cand_n is None:
                continue
            is_end = i + size == len(bars)
            res = _process_item(
                (
                    "rare_mode_jrp",
                    source,
                    f"{source_id}#b{i}_{size}",
                    group_id,
                    split,
                    is_end,
                    cand_n,
                    None,
                )
            )
            if res[0] == "classified" and not res[3]["label"]["holds"] and (res[3].get("token_len") or 9999) <= 1024:
                accepted.append(res[3])
                i += size
                picked = True
                break
        if not picked:
            i += 1

    if not accepted:
        return ("jrp_skip", "no_clean_span", [])
    return ("jrp_ok", "sliced", accepted)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/unified-v041")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-omr", type=int, default=None)
    ap.add_argument("--limit-jrp", type=int, default=None)
    args = ap.parse_args()

    out = args.out.resolve()
    cls_path = out / "classified.jsonl"
    unc_path = out / "uncovered.jsonl"
    sum_path = out / "summary.json"
    if not cls_path.is_file() or not unc_path.is_file():
        raise FileNotFoundError(f"Expected existing unified corpus in {out}")

    started = time.monotonic()
    state = SummaryState()
    base_summary = state.load_existing(out, load_summary_history=True)
    print(
        canonical(
            dict(
                stage="loaded",
                existing_classified=state.classified_count,
                existing_uncovered=state.uncovered_count,
            )
        ),
        flush=True,
    )

    omr_root = WQ_ROOT / "data/raw/chinese-folk-songs-omr"
    omr_jobs = [
        (str(p.relative_to(omr_root)), str(p))
        for p in sorted(omr_root.rglob("*.musicxml"))
    ]
    if args.limit_omr is not None:
        omr_jobs = omr_jobs[: args.limit_omr]

    jrp_jobs = []
    with unc_path.open("rb") as f:
        for ln in f:
            r = json.loads(ln)
            src = r.get("source")
            if src not in ("jrp", "project_1520s"):
                continue
            meter = ((r.get("label") or {}).get("meter") or {}).get("initial")
            fac = MENSURAL_SCALE.get(meter)
            if fac is None:
                continue
            jrp_jobs.append((src, r["source_id"], r["group_id"], r["split"], r["abc"], fac))
            if args.limit_jrp is not None and len(jrp_jobs) >= args.limit_jrp:
                break

    stats = Counter()
    mode_gains = Counter()
    source_gains = Counter()

    with cls_path.open("a", encoding="utf-8") as cls_f, ProcessPoolExecutor(max_workers=args.workers) as ex:
        def admit(recs: list[dict], tag: str) -> None:
            for rec in recs:
                fp = bytes.fromhex(rec["fp"])
                if fp in state.seen_fp:
                    stats[f"{tag}_dup"] += 1
                    continue
                state.seen_fp.add(fp)
                state.record_valid("classified", rec)
                cls_f.write(canonical(rec) + "\n")
                stats[f"{tag}_added"] += 1
                source_gains[rec["source"]] += 1
                mode_gains[f"decl:{rec['label']['tonality']['mode']}"] += 1
                for cm in rec["compatible_modes"]:
                    mode_gains[f"compat:{cm.split(':', 1)[0]}"] += 1

        for tag_status, reason, recs in ex.map(_process_omr_xml, omr_jobs, chunksize=64):
            stats["omr_scanned"] += 1
            stats[f"{tag_status}:{reason}"] += 1
            admit(recs, "omr")
        cls_f.flush()
        print(canonical(dict(stage="omr_done", scanned=stats["omr_scanned"], added=stats["omr_added"], dup=stats["omr_dup"])), flush=True)

        for tag_status, reason, recs in ex.map(_process_jrp_item, jrp_jobs, chunksize=32):
            stats["jrp_scanned"] += 1
            stats[f"{tag_status}:{reason}"] += 1
            admit(recs, "jrp")
        cls_f.flush()
        print(canonical(dict(stage="jrp_done", scanned=stats["jrp_scanned"], added=stats["jrp_added"], dup=stats["jrp_dup"])), flush=True)

    ingestion_report = dict(
        elapsed_seconds=round(time.monotonic() - started, 1),
        total_rare_mode_omr=state.pool_stats["rare_mode_omr"]["unique_classified"],
        total_rare_mode_jrp=state.pool_stats["rare_mode_jrp"]["unique_classified"],
        omr_scanned=stats["omr_scanned"],
        omr_added=stats["omr_added"],
        omr_duplicates=stats["omr_dup"],
        jrp_scanned=stats["jrp_scanned"],
        jrp_added=stats["jrp_added"],
        jrp_duplicates=stats["jrp_dup"],
        added_by_source=dict(source_gains),
        added_mode_exposure=dict(mode_gains.most_common()),
        outcome_counts=dict(stats),
    )
    summary = state.build_summary(
        time.monotonic() - started,
        base_summary=base_summary,
        extra_sections={"rare_mode_ingestion": ingestion_report},
    )
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        canonical(
            dict(
                status="complete",
                unique_classified=state.classified_count,
                unique_uncovered=state.uncovered_count,
                omr_added=stats["omr_added"],
                jrp_added=stats["jrp_added"],
                elapsed=round(time.monotonic() - started, 1),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

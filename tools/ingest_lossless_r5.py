#!/usr/bin/env python3
"""Rescue lossless natural R5 spans from non-clean classified and uncovered S5 pieces.

Without altering any pitch or rhythmic duration, extracts clean, hold-free,
non-overlapping 4/8/16-bar R5 segments (sharing the parent `group_id` and `split`
for strict holdout isolation) and appends unique ones to `unified-v041`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

from ingest_rare_modes import MUSIC_KINDS, _extract_bar_spans, compute_bar_state, verify_bar_slice
from solfege.notation.events import lex_abc
from solfege.notation.parser import analyze_abc
from solfege.rules.score import label_score
from solfege.training.pretrain.corpus import canonical, normalize
from unify_corpus import SummaryState, _process_item


def _extract_lossless_r5_job(job: tuple[str, str, str, str, str, bool]) -> tuple[str, list[dict]]:
    """Slice non-overlapping clean R5 spans from one candidate parent row."""
    source, source_id, group_id, split, abc_raw, parent_short_cls = job
    try:
        abc = normalize(abc_raw)
        events = lex_abc(abc)
        parsed = analyze_abc(abc)
        body = next((e.start for e in events if e.kind in MUSIC_KINDS), None)
        if body is None:
            return ("no_body", [])
        bars = _extract_bar_spans(abc, events, body)
        if len(bars) != len(parsed["bar_durations_quarters"]):
            return ("bar_count_mismatch", [])
    except Exception as exc:
        return (f"parse:{type(exc).__name__}", [])

    durs = [Fraction(d) for d in parsed["bar_durations_quarters"]]
    notes_all = parsed["notation_notes"]
    bar_notes_list = [[] for _ in bars]
    bi = 0
    for note in notes_all:
        off = note["offset"]
        while bi < len(bars) and (bars[bi] is None or off >= bars[bi][1]):
            bi += 1
        if bi < len(bars) and bars[bi] is not None and bars[bi][0] <= off < bars[bi][1]:
            bar_notes_list[bi].append(note)

    bar_hdr, bar_bad, sep_bad = compute_bar_state(abc, events, body, bars)
    bar_tuplets = [
        0 if span is None else (abc[span[0] : span[1]].count("(3") + abc[span[0] : span[1]].count("(2"))
        for span in bars
    ]

    accepted = []
    used_bars = [False] * len(bars)
    failed_windows: set[tuple[int, int]] = set()
    noncompat_hits: dict[tuple[int, int], tuple[str, dict]] = {}

    def scan_pass(*, require_scale_compatible: bool) -> None:
        i = 0
        while i <= len(bars) - 4:
            picked = False
            for size in (16, 8, 4):
                if i + size > len(bars):
                    continue
                key = (i, size)
                if key in failed_windows:
                    continue
                if any(used_bars[k] or bars[k] is None or bar_bad[k] for k in range(i, i + size)) or any(
                    sep_bad[k] for k in range(i, i + size - 1)
                ):
                    continue
                if key in noncompat_hits:
                    cand_n, lbl = noncompat_hits[key]
                else:
                    if sum(bar_tuplets[i : i + size]) < 2:
                        failed_windows.add(key)
                        continue
                    cand_n = verify_bar_slice(abc, bars, durs, bar_notes_list, bar_hdr[i], i, size)
                    if cand_n is None:
                        failed_windows.add(key)
                        continue
                    lbl = label_score(cand_n)
                    if lbl["status"] != "classified" or lbl["holds"] or lbl.get("rhythm") != 5:
                        failed_windows.add(key)
                        continue
                    if require_scale_compatible and lbl["tonality"]["scale_compatible"] is not True:
                        noncompat_hits[key] = (cand_n, lbl)
                        continue
                is_end = i + size == len(bars)
                res = _process_item(
                    (
                        "lossless_r5",
                        source,
                        f"{source_id}#r5b{i}_{size}",
                        group_id,
                        split,
                        is_end,
                        cand_n,
                        lbl,
                    )
                )
                if res[0] != "classified" or (res[3].get("token_len") or 9999) > 1024:
                    failed_windows.add(key)
                    continue
                rec = res[3]
                accepted.append(rec)
                for k in range(i, i + size):
                    used_bars[k] = True
                i += size
                picked = True
                break
            if not picked:
                i += 1

    # Prioritize clean scale-compatible spans first so chromatic extensions do not swallow them.
    scan_pass(require_scale_compatible=True)
    if not parent_short_cls:
        scan_pass(require_scale_compatible=False)

    return ("ok" if accepted else "no_clean_r5_span", accepted)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/unified-v041")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    cls_path = out / "classified.jsonl"
    unc_path = out / "uncovered.jsonl"
    sum_path = out / "summary.json"
    if not cls_path.is_file() or not unc_path.is_file():
        raise FileNotFoundError(f"Expected existing unified corpus in {out}")

    started = time.monotonic()
    state = SummaryState()
    jobs: list[tuple] = []
    existing_clean_r5_groups: set[str] = set()
    group_splits: dict[str, str] = {}

    def on_record(kind: str, r: dict) -> None:
        gid, sp = r["group_id"], r["split"]
        if group_splits.setdefault(gid, sp) != sp:
            raise ValueError(f"Cross-split group in corpus: {gid}")
        lbl = r["label"]
        if kind == "classified":
            if lbl.get("rhythm") == 5:
                sc = lbl["tonality"]["scale_compatible"] is True
                bars = (lbl.get("length") or {}).get("target_bars") or 0
                if sc and not lbl["holds"] and 1 <= bars <= 32:
                    existing_clean_r5_groups.add(gid)
                elif r["source"] != "r5-review":
                    parent_short = (not lbl["holds"]) and 1 <= bars <= 32
                    jobs.append((r["source"], r["source_id"], gid, sp, r["abc"], parent_short))
        elif lbl.get("rhythm") == 5 or lbl.get("rhythm_peak") == 5:
            jobs.append((r["source"], r["source_id"], gid, sp, r["abc"], False))

    base_summary = state.load_existing(out, load_summary_history=True, on_record=on_record)
    if args.limit is not None:
        jobs = jobs[: args.limit]
    print(
        canonical(
            dict(
                stage="loaded",
                existing_classified=state.classified_count,
                existing_uncovered=state.uncovered_count,
                existing_clean_r5_groups=len(existing_clean_r5_groups),
                candidate_parents=len(jobs),
            )
        ),
        flush=True,
    )

    stats = Counter()
    by_source = Counter()
    by_split = Counter()
    by_pitch_clean = Counter()
    by_meter_bars_clean = Counter()
    net_new_clean_groups: set[str] = set()
    admitted: list[dict] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, (outcome, recs) in enumerate(ex.map(_extract_lossless_r5_job, jobs, chunksize=1), 1):
            stats[f"parent:{outcome}"] += 1
            for rec in recs:
                fp = bytes.fromhex(rec["fp"])
                if fp in state.seen_fp:
                    stats["dup_fp"] += 1
                    continue
                if group_splits.get(rec["group_id"]) != rec["split"]:
                    raise ValueError(f"Split mismatch for {rec['group_id']}")
                state.seen_fp.add(fp)
                state.record_valid("classified", rec)
                admitted.append(rec)
                stats["added_total"] += 1
                by_source[rec["source"]] += 1
                by_split[rec["split"]] += 1
                sc = rec["label"]["tonality"]["scale_compatible"] is True
                if sc:
                    stats["added_clean_scale_compatible"] += 1
                    by_pitch_clean[f"P{rec['label']['pitch']}"] += 1
                    by_meter_bars_clean[
                        f"{rec['label']['meter']['initial']}#B{rec['label']['length']['target_bars']}"
                    ] += 1
                    if rec["group_id"] not in existing_clean_r5_groups:
                        net_new_clean_groups.add(rec["group_id"])
                else:
                    stats["added_non_compatible"] += 1
            if idx % 100 == 0 or idx == len(jobs):
                print(
                    canonical(
                        dict(
                            stage="scanning",
                            processed=idx,
                            total=len(jobs),
                            added=stats["added_total"],
                            clean_groups=len(net_new_clean_groups),
                            elapsed=round(time.monotonic() - started, 1),
                        )
                    ),
                    flush=True,
                )

    stats["net_new_clean_r5_groups"] = len(net_new_clean_groups)

    if not args.dry_run:
        with cls_path.open("a", encoding="utf-8") as cls_f:
            for rec in admitted:
                cls_f.write(canonical(rec) + "\n")
        report = dict(
            elapsed_seconds=round(time.monotonic() - started, 1),
            candidates_scanned=len(jobs),
            added_total=stats["added_total"],
            added_clean_scale_compatible=stats["added_clean_scale_compatible"],
            added_non_compatible=stats["added_non_compatible"],
            net_new_clean_r5_groups=len(net_new_clean_groups),
            duplicates_skipped=stats["dup_fp"],
            added_by_source=dict(by_source.most_common()),
            added_by_split=dict(by_split),
            added_clean_by_pitch=dict(sorted(by_pitch_clean.items())),
            added_clean_by_meter_bars=dict(by_meter_bars_clean.most_common()),
            outcomes=dict(stats),
        )
        summary = state.build_summary(
            time.monotonic() - started,
            base_summary=base_summary,
            extra_sections={"lossless_r5_ingestion": report},
        )
        sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        canonical(
            dict(
                status="dry_run" if args.dry_run else "complete",
                unique_classified=state.classified_count,
                unique_uncovered=state.uncovered_count,
                added_total=stats["added_total"],
                added_clean_scale_compatible=stats["added_clean_scale_compatible"],
                added_non_compatible=stats["added_non_compatible"],
                net_new_clean_r5_groups=len(net_new_clean_groups),
                added_clean_by_pitch=dict(sorted(by_pitch_clean.items())),
                added_clean_by_meter_bars=dict(by_meter_bars_clean.most_common()),
                added_by_split=dict(by_split),
                added_by_source=dict(by_source.most_common()),
                elapsed=round(time.monotonic() - started, 1),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

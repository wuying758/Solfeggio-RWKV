#!/usr/bin/env python3
"""Plan and build pretrain-v2 from unified-v041 with strict anti-leakage isolation.

Two-phase workflow:
  1. --plan-only: reserves dedicated modal/pentatonic/R5 holdout groups for downstream
     evaluation, clusters all eligible parents via isolate() across group_id & musical
     fingerprint, runs bidirectional 12-note melody_windows near-duplicate filtering to
     protect held-out validation/test/reserved tunes, and writes a reusable plan file.
  2. Build phase: expands retained train parents across shifts -6..+6 (validation/test
     shift=0 only), verifies MIDI 36..84 and <=1024 tokens with 15% condition dropout,
     and streams train/validation/test.jsonl + index.json + manifest.json + report.json.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import heapq
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from solfege.notation.parser import analyze_abc
from solfege.rules.score import STANDARD
from solfege.training.core.schema import SegmentRef
from solfege.training.pretrain.build import _augment, _prepare, _save
from solfege.training.pretrain.corpus import canonical, fingerprint, isolate, normalize
from solfege.training.pretrain.relabel import WINDOW, melody_windows

PENTATONIC_MODES = ("gong", "shang", "jue", "zhi", "yu")
CHURCH_MODES = ("dorian", "phrygian", "lydian", "mixolydian")
DEFAULT_SHIFTS = tuple(range(-6, 7))
RESERVED_SPLIT = "heldout_reserved"
SCARCE_VALIDATION_MODES = frozenset(("phrygian", "lydian"))
# Stratified parent-row quotas promoted from pure-candidate clusters to expand pretrain validation (~2,000 total).
DEFAULT_VALIDATION_QUOTAS: dict[str, int] = {
    "pdmx": 400,
    "humdrum_full": 160,
    "essen": 160,
    "bach370": 120,
    "humdrum": 120,
    "chinese_folk_omr": 100,
    "jrp": 100,
    "mtd": 60,
    "thesession": 60,
    "the_session": 50,
    "irishman_train": 40,
    "openscore_lieder": 40,
    "project_1520s": 35,
    "dcml": 30,
    "norbeck": 30,
    "lieder": 20,
    "humdrum_bach": 15,
    "humdrum_corelli": 15,
    "chinese_folk_anthology": 15,
    "asap": 4,
}


def _prepare_row(row: dict) -> tuple[dict | None, str | None]:
    """Prepare one classified record and attach its 12-note melody windows."""
    # _prepare expects source/source_id/group/split/abc/label.
    prep_in = dict(
        source=row["source"],
        source_id=row["source_id"],
        group=row["group_id"],
        split=row["split"],
        abc=row["abc"],
        label=row["label"],
    )
    record, reason = _prepare(prep_in)
    if record is None:
        return None, reason
    try:
        windows = melody_windows(record["abc"])
    except (ValueError, TypeError) as exc:
        return None, "windows:" + str(exc).split(":")[0][:80]
    record["windows"] = windows
    record["raw_pool"] = row.get("pool", "")
    record["raw_rhythm"] = row["label"].get("rhythm")
    record["raw_pitch"] = row["label"].get("pitch")
    record["raw_mode"] = row["label"]["tonality"]["mode"]
    record["raw_compat"] = row["label"]["tonality"]["scale_compatible"] is True
    record["raw_holds"] = bool(row["label"].get("holds"))
    record["raw_compat_modes"] = row.get("compatible_modes") or []
    return record, None


def _select_reserved_holdouts(
    records: list[dict],
    *,
    chinese_target: int = 30,
    church_target: int = 30,
    r5_target: int = 10,
    seed: int = 20261205,
) -> tuple[dict[str, dict], Counter]:
    """Deterministically reserve rare-mode, pentatonic, and R5 candidate groups out of pretrain."""
    rng = random.Random(seed)
    by_gid: dict[str, list[dict]] = defaultdict(list)
    held_existing = {r["group"] for r in records if r["split"] in ("validation", "test")}
    for r in records:
        if r["split"] == "candidate" and r["group"] not in held_existing:
            by_gid[r["group"]].append(r)

    reserved: dict[str, dict] = {}
    counts: Counter = Counter()

    def pick_from_buckets(
        buckets: list[tuple[str, list[str]]],
        total_limit: int,
        category: str,
    ) -> None:
        picked = 0
        # Round-robin across requested mode/P buckets and balance val/test within each bucket.
        idx_map = {name: 0 for name, _ in buckets}
        bucket_picked = Counter()
        while picked < total_limit:
            progressed = False
            for name, gids in buckets:
                if picked >= total_limit:
                    break
                while idx_map[name] < len(gids):
                    gid = gids[idx_map[name]]
                    idx_map[name] += 1
                    if gid in reserved:
                        continue
                    role = "validation" if bucket_picked[name] % 2 == 0 else "test"
                    bucket_picked[name] += 1
                    reserved[gid] = dict(category=category, bucket=name, role=role)
                    counts[f"{category}/{name}/{role}"] += 1
                    picked += 1
                    progressed = True
                    break
            if not progressed:
                break

    # 1. Chinese OMR pentatonic holdouts (prefer strict pentatonic / single-mode matches).
    cn_buckets = {m: [] for m in PENTATONIC_MODES}
    for gid, rows in sorted(by_gid.items()):
        r0 = rows[0]
        if r0["raw_pool"] != "rare_mode_omr" or r0["raw_holds"] or not r0["raw_compat"]:
            continue
        modes = [cm.split(":", 1)[0] for cm in r0["raw_compat_modes"] if cm.split(":", 1)[0] in cn_buckets]
        if modes:
            # Prefer pieces compatible with fewer competing modes first so pentatonic modes stay distinct.
            for m in modes:
                cn_buckets[m].append((len(modes), gid))
    cn_sorted = []
    for m in PENTATONIC_MODES:
        items = list(cn_buckets[m])
        rng.shuffle(items)
        items.sort(key=lambda x: x[0])
        cn_sorted.append((m, [gid for _, gid in items]))
    pick_from_buckets(cn_sorted, chinese_target, "chinese_omr")

    # 2. Renaissance church-mode holdouts (`jrp` / `project_1520s`).
    ch_buckets = {m: [] for m in CHURCH_MODES}
    for gid, rows in sorted(by_gid.items()):
        if gid in reserved:
            continue
        for r in rows:
            if r["raw_pool"] != "rare_mode_jrp" or r["raw_holds"] or not r["raw_compat"]:
                continue
            for cm in r["raw_compat_modes"]:
                m = cm.split(":", 1)[0]
                if m in ch_buckets and gid not in ch_buckets[m]:
                    ch_buckets[m].append(gid)
    ch_sorted = []
    for m in CHURCH_MODES:
        gids = list(ch_buckets[m])
        rng.shuffle(gids)
        ch_sorted.append((m, gids))
    pick_from_buckets(ch_sorted, church_target, "church_jrp")

    # 3. Natural clean R5 holdouts across P1..P5.
    r5_buckets = {f"P{p}": [] for p in range(1, 6)}
    for gid, rows in sorted(by_gid.items()):
        if gid in reserved:
            continue
        for r in rows:
            if r["raw_rhythm"] == 5 and not r["raw_holds"] and r["raw_compat"] and r["source"] != "r5-review":
                p_key = f"P{r['raw_pitch']}"
                if gid not in r5_buckets[p_key]:
                    r5_buckets[p_key].append(gid)
    r5_sorted = []
    for p_key in sorted(r5_buckets):
        gids = list(r5_buckets[p_key])
        rng.shuffle(gids)
        r5_sorted.append((p_key, gids))
    pick_from_buckets(r5_sorted, r5_target, "natural_r5")

    return reserved, counts


def _expand_validation_clusters(
    iso_keep: list[dict],
    reserved_meta: dict[str, dict],
    *,
    validation_quotas: dict[str, int],
    r5_validation_target: int,
    seed: int,
) -> tuple[dict[str, int], dict[str, int]]:
    """Promote whole pure-candidate clusters into validation while preserving scarce modes and >=75% train."""
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for r in iso_keep:
        by_cluster[r["cluster_id"]].append(r)

    eligible: list[tuple[str, list[dict]]] = []
    for cid, members in sorted(by_cluster.items()):
        if any(
            m["split"] != "train"
            or m["original_split"] != "candidate"
            or m["group"] in reserved_meta
            or m["raw_mode"] in SCARCE_VALIDATION_MODES
            for m in members
        ):
            continue
        eligible.append((cid, members))

    by_source: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    r5_clusters: list[tuple[str, list[dict]]] = []
    for cid, members in eligible:
        primary_source = Counter(m["source"] for m in members).most_common(1)[0][0]
        by_source[primary_source].append((cid, members))
        if any(m["raw_rhythm"] == 5 and m["source"] != "r5-review" for m in members):
            r5_clusters.append((cid, members))

    rng = random.Random(seed + 17)
    promoted_cids: set[str] = set()
    promoted_by_source: Counter = Counter()
    promoted_r5_rows = 0

    def promote(cid: str, members: list[dict]) -> None:
        nonlocal promoted_r5_rows
        promoted_cids.add(cid)
        for m in members:
            m["split"] = "validation"
            promoted_by_source[m["source"]] += 1
            if m["raw_rhythm"] == 5:
                promoted_r5_rows += 1

    # 1. Promote a small R5 validation slice only if ample R5 clusters remain for training (<=25%).
    if r5_validation_target > 0 and len(r5_clusters) >= 4:
        r5_pool = list(r5_clusters)
        rng.shuffle(r5_pool)
        r5_pool.sort(key=lambda item: len(item[1]))
        max_r5_clusters = len(r5_pool) // 4
        r5_picked = 0
        for cid, members in r5_pool:
            if r5_picked >= max_r5_clusters or promoted_r5_rows >= r5_validation_target:
                break
            promote(cid, members)
            r5_picked += 1

    # 2. Promote stratified source quotas while ensuring each source keeps >=75% of candidate clusters in train.
    for src, target_rows in validation_quotas.items():
        if target_rows <= 0:
            continue
        pool = list(by_source.get(src, ()))
        if len(pool) < 4:
            continue
        max_clusters = len(pool) // 4
        already_rows = promoted_by_source[src]
        already_clusters = sum(1 for cid, _ in pool if cid in promoted_cids)
        if already_rows >= target_rows or already_clusters >= max_clusters:
            continue
        # Prefer moderate-sized clusters so multi-segment works (e.g. jrp) do not massively overshoot row targets.
        rng.shuffle(pool)
        pool.sort(key=lambda item: (len(item[1]) > 16, len(item[1])))
        for cid, members in pool:
            if cid in promoted_cids:
                continue
            if already_clusters >= max_clusters or already_rows >= target_rows:
                break
            if len(members) > 16 and already_rows > 0:
                continue
            promote(cid, members)
            already_rows += len(members)
            already_clusters += 1

    val_sources = Counter(m["source"] for m in iso_keep if m["split"] == "validation")
    return dict(val_sources.most_common()), dict(
        promoted_clusters=len(promoted_cids),
        promoted_rows=sum(promoted_by_source.values()),
        promoted_r5_rows=promoted_r5_rows,
        promoted_by_source=dict(promoted_by_source.most_common()),
    )


def _filter_near_duplicates(
    kept: list[dict],
    near_duplicate: float,
) -> tuple[list[dict], list[dict], dict[str, int]]:
    """Drop candidate/train tunes overlapping >= threshold with validation/test/reserved tunes."""
    held_rows = [r for r in kept if r["split"] in ("validation", "test", RESERVED_SPLIT)]
    win_to_held: dict[int, list[int]] = defaultdict(list)
    held_win_len: list[int] = []
    for hid, r in enumerate(held_rows):
        u_wins = set(r["windows"])
        held_win_len.append(len(u_wins))
        for w in u_wins:
            win_to_held[w].append(hid)

    final_kept: list[dict] = []
    near_dups: list[dict] = []
    drop_counts = Counter()

    for r in kept:
        sp = r["split"]
        if sp in ("validation", "test", RESERVED_SPLIT):
            final_kept.append(r)
            continue
        # Only protect against leakage; train/candidate overlapping held-out windows is dropped.
        wins = r["windows"]
        if wins and win_to_held:
            hit_per_held: dict[int, set[int]] = defaultdict(set)
            cand_hits = 0
            for w in wins:
                hids = win_to_held.get(w)
                if hids:
                    cand_hits += 1
                    for hid in hids:
                        hit_per_held[hid].add(w)
            cand_cov = cand_hits / len(wins)
            max_held_cov = max(
                (len(ws) / held_win_len[hid] for hid, ws in hit_per_held.items() if held_win_len[hid] > 0),
                default=0.0,
            )
            cov = max(cand_cov, max_held_cov)
            if cov >= near_duplicate:
                near_dups.append(
                    dict(
                        sample_id=r["sample_id"],
                        source=r["source"],
                        group=r["group"],
                        original_split=r["original_split"],
                        coverage=round(cov, 4),
                    )
                )
                drop_counts[r["original_split"]] += 1
                continue
        final_kept.append(r)

    return final_kept, near_dups, dict(drop_counts)


def build_plan(
    labels: Path,
    *,
    workers: int = 6,
    near_duplicate: float = 0.5,
    chinese_holdout: int = 30,
    church_holdout: int = 30,
    r5_holdout: int = 10,
    r5_validation_target: int = 10,
    validation_quotas: dict[str, int] | None = None,
    seed: int = 20261205,
    limit: int | None = None,
) -> dict:
    """Scan unified-v041/classified.jsonl, reserve holdouts, isolate clusters, and dedup windows."""
    started = time.monotonic()
    eligible_rows = []
    skipped = Counter()
    with labels.open("rb") as f:
        for raw in f:
            row = json.loads(raw)
            b = (row.get("label", {}).get("length") or {}).get("target_bars")
            tlen = row.get("token_len") or 9999
            if type(b) is not int or not 1 <= b <= 32:
                skipped["bars_outside_1_32"] += 1
                continue
            if tlen > 1024:
                skipped["token_len_over_1024"] += 1
                continue
            eligible_rows.append(row)
            if limit is not None and len(eligible_rows) >= limit:
                break

    print(
        canonical(dict(stage="plan_loaded", eligible=len(eligible_rows), skipped=dict(skipped))),
        flush=True,
    )

    records: list[dict] = []
    prep_rejected = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rec, reason in pool.map(_prepare_row, eligible_rows, chunksize=256):
            if rec is not None:
                rec["original_split"] = rec["split"]
                records.append(rec)
            else:
                prep_rejected[reason] += 1

    reserved_meta, reserved_counts = _select_reserved_holdouts(
        records,
        chinese_target=chinese_holdout,
        church_target=church_holdout,
        r5_target=r5_holdout,
        seed=seed,
    )

    # Mark splits before isolate(): treat candidate as train for clustering, reserved as held-out.
    for r in records:
        if r["group"] in reserved_meta:
            r["split"] = RESERVED_SPLIT
        elif r["split"] == "candidate":
            r["split"] = "train"
        elif r["split"] not in ("train", "validation", "test"):
            raise ValueError(f"Unexpected split: {r['split']}")

    # Adapt isolate() priority locally by promoting RESERVED_SPLIT -> temporarily "heldout" via wrapper
    # or running isolate() on train/validation/test after mapping RESERVED_SPLIT -> validation during isolation.
    iso_records = []
    for r in records:
        copy = dict(r)
        if r["split"] == RESERVED_SPLIT:
            copy["split"] = "validation"
        iso_records.append(copy)
    iso_keep, iso_held = isolate(iso_records)
    # Restore RESERVED_SPLIT on keep rows whose group is reserved (keep cluster_id from isolate).
    for r in iso_keep:
        if r["group"] in reserved_meta:
            r["split"] = RESERVED_SPLIT

    pre_dup_kept, near_dups_initial, dup_counts_initial = _filter_near_duplicates(iso_keep, near_duplicate)

    quotas = DEFAULT_VALIDATION_QUOTAS if validation_quotas is None else validation_quotas
    validation_sources, validation_expansion = _expand_validation_clusters(
        pre_dup_kept,
        reserved_meta,
        validation_quotas=quotas,
        r5_validation_target=r5_validation_target,
        seed=seed,
    )

    final_kept, near_dups_val, dup_counts_val = _filter_near_duplicates(pre_dup_kept, near_duplicate)
    near_dups = near_dups_initial + near_dups_val
    near_dup_counts = dict(Counter(dup_counts_initial) + Counter(dup_counts_val))

    parents_out = []
    reserved_out = []
    parent_stats = Counter()
    source_counts = Counter()
    mode_counts = Counter()
    r5_counts = Counter()

    for r in final_kept:
        # Remove heavy window hashes before persisting plan.
        meta_keys = ("sample_id", "source", "source_id", "group", "cluster_id", "split", "original_split", "abc", "fingerprint")
        slim = {k: r[k] for k in meta_keys}
        if r["split"] == RESERVED_SPLIT:
            info = reserved_meta[r["group"]]
            reserved_out.append({**slim, **info})
            parent_stats[f"reserved/{info['category']}"] += 1
        else:
            parents_out.append(slim)
            parent_stats[r["split"]] += 1
            if r["split"] == "train":
                source_counts[r["source"]] += 1
                mode_counts[r["raw_mode"]] += 1
                if r["raw_rhythm"] == 5:
                    r5_counts[f"P{r['raw_pitch']}"] += 1

    held_cross_slim = [
        {k: r[k] for k in ("sample_id", "group", "split", "cluster_id", "fingerprint")}
        for r in iso_held
    ]

    summary = dict(
        standard=STANDARD,
        source_labels=str(labels.resolve()),
        skipped_pre_filter=dict(skipped),
        prep_rejected=dict(prep_rejected),
        parsed_parents=len(records),
        reserved_groups=len(reserved_meta),
        reserved_breakdown=dict(reserved_counts),
        reserved_rows=len(reserved_out),
        cross_split_held=len(held_cross_slim),
        near_duplicate_threshold=near_duplicate,
        near_duplicate_dropped=len(near_dups),
        near_duplicate_by_original_split=near_dup_counts,
        retained_parents=dict(parent_stats),
        validation_sources=validation_sources,
        validation_expansion=validation_expansion,
        train_sources=dict(source_counts.most_common()),
        train_declared_modes=dict(mode_counts.most_common()),
        train_r5_parents=dict(sorted(r5_counts.items())),
        elapsed_seconds=round(time.monotonic() - started, 1),
    )
    return dict(
        summary=summary,
        parents=parents_out,
        reserved_holdouts=reserved_out,
        held_cross_split=held_cross_slim,
        held_near_duplicate=near_dups,
    )


def _write_json_atomic(path: Path, obj: object) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(canonical(obj) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_index_from_partial(partial_path: Path, out_path: Path) -> None:
    tmp = out_path.with_name(f"{out_path.name}.tmp")
    with partial_path.open("rb") as src, tmp.open("wb") as dst:
        dst.write(b"[")
        first = True
        for raw in src:
            stripped = raw.rstrip(b"\r\n")
            if not stripped:
                continue
            if not first:
                dst.write(b",")
            dst.write(stripped)
            first = False
        dst.write(b"]\n")
    os.replace(tmp, out_path)


def _record_row_stats(
    row: dict,
    *,
    counts: Counter,
    tokens: Counter,
    sources: Counter,
    grades: Counter,
    modes: Counter,
    q: Counter,
    joint: Counter,
    accepted: set[tuple[str, str]],
    group_splits: dict[str, str],
) -> None:
    split = row["split"]
    gid = row["group_id"]
    if group_splits.setdefault(gid, split) != split:
        raise ValueError(f"Cross-split group detected during write: {gid}")
    counts[split] += 1
    tokens[split] += sum(row["loss_mask"])
    sources[f"{split}/{row['source']}"] += 1
    lbl = row["label"]
    grades[f"{split}/P{lbl['pitch']}/R{lbl['rhythm']}"] += 1
    modes[f"{split}/{lbl['tonality']['mode']}"] += 1
    q[f"{split}/{lbl['tempo']['status']}"] += 1
    joint[split] += int(
        lbl["pitch"] is not None
        and lbl["rhythm"] is not None
        and (not lbl["holds"])
        and (lbl["tonality"]["scale_compatible"] is True)
    )
    accepted.add((split, row["sample_id"]))


def _prepare_resume(
    out: Path,
    plan: dict,
    parents: list[dict],
    *,
    shifts: tuple[int, ...],
    context: int,
    limit: int | None,
) -> dict:
    """Validate and reconcile an interrupted build directory (with or without build-state.json)."""
    if (out / "manifest.json").exists() or (out / "report.json").exists():
        raise FileExistsError(f"Build already completed in {out}")
    summary_path = out / "plan-summary.json"
    if summary_path.is_file():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing_summary != plan["summary"]:
            raise ValueError("Existing plan-summary.json does not match --plan")

    state_path = out / "build-state.json"
    partial_path = out / "index.partial.jsonl"
    splits = ("train", "validation", "test")

    counts = Counter()
    rejected = Counter()
    grades = Counter()
    sources = Counter()
    modes = Counter()
    tokens = Counter()
    q = Counter()
    joint = Counter()
    accepted: set[tuple[str, str]] = set()
    group_splits: dict[str, str] = {}

    if state_path.is_file() and partial_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            state.get("shifts") != list(shifts)
            or state.get("context") != context
            or state.get("limit") != limit
            or state.get("total_parents") != len(parents)
        ):
            raise ValueError("Existing build-state.json parameters do not match current build arguments")

        offsets = state["offsets"]
        for split in splits:
            p = out / f"{split}.jsonl"
            target = offsets[split]
            if not p.is_file() or p.stat().st_size < target:
                raise ValueError(f"Cannot resume: {p} is shorter than recorded offset {target}")
            with p.open("r+b") as f:
                f.truncate(target)

        idx_target = offsets["index_partial"]
        if partial_path.stat().st_size < idx_target:
            raise ValueError(f"Cannot resume: {partial_path} is shorter than recorded offset {idx_target}")
        with partial_path.open("r+b") as f:
            f.truncate(idx_target)
            f.seek(0)
            for raw in f:
                if not raw.strip():
                    continue
                ref = json.loads(raw)
                gid, sp = ref["group_id"], ref["split"]
                if group_splits.setdefault(gid, sp) != sp:
                    raise ValueError(f"Cross-split group detected in partial index: {gid}")
                accepted.add((sp, ref["sample_id"]))

        counts.update(state["counts"])
        rejected.update(state["rejected"])
        grades.update(state["grades"])
        sources.update(state["sources"])
        modes.update(state["modes"])
        tokens.update(state["tokens"])
        q.update(state["q"])
        joint.update(state["joint"])
        return dict(
            completed_parents=int(state["completed_parents"]),
            prior_elapsed=float(state.get("elapsed_seconds", 0.0)),
            counts=counts,
            rejected=rejected,
            grades=grades,
            sources=sources,
            modes=modes,
            tokens=tokens,
            q=q,
            joint=joint,
            accepted=accepted,
            group_splits=group_splits,
            recovered_without_checkpoint=False,
        )

    # Legacy recovery when build-state.json is absent: match existing clean JSONL rows against `parents`.
    expected_by_split: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    for idx, p in enumerate(parents):
        expected_by_split[p["split"]].append((idx, f"{p['source']}:{p['source_id']}", p["group"], p["fingerprint"]))

    parsed_by_split: dict[str, list[tuple[int, int, int, dict]]] = {}
    max_parent_idx = -1

    for split in splits:
        p = out / f"{split}.jsonl"
        if not p.is_file():
            parsed_by_split[split] = []
            continue
        expected = expected_by_split[split]
        cursor = 0
        current_key: tuple[str, str, str] | None = None
        current_idx = -1
        items: list[tuple[int, int, int, dict]] = []
        valid_end = 0
        with p.open("rb") as f:
            while True:
                offset = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    break
                try:
                    row = json.loads(raw)
                except ValueError:
                    break
                key = (row["sample_id"], row["original_group"], row["fingerprint"])
                if key != current_key:
                    while cursor < len(expected) and expected[cursor][1:] != key:
                        cursor += 1
                    if cursor >= len(expected):
                        raise ValueError(f"Existing {split}.jsonl row {key[0]} does not align with plan")
                    current_key = key
                    current_idx = expected[cursor][0]
                    cursor += 1
                items.append((current_idx, offset, len(raw), row))
                valid_end = offset + len(raw)
                if current_idx > max_parent_idx:
                    max_parent_idx = current_idx
        if p.stat().st_size != valid_end:
            with p.open("r+b") as f:
                f.truncate(valid_end)
        parsed_by_split[split] = items

    if max_parent_idx < 0:
        partial_path.write_bytes(b"")
        return dict(
            completed_parents=0,
            prior_elapsed=0.0,
            counts=counts,
            rejected=rejected,
            grades=grades,
            sources=sources,
            modes=modes,
            tokens=tokens,
            q=q,
            joint=joint,
            accepted=accepted,
            group_splits=group_splits,
            recovered_without_checkpoint=True,
        )

    # Drop the highest matched parent index across splits because its shift expansion may be incomplete.
    kept_refs_by_split: list[list[tuple[int, int, bytes]]] = []
    for split in splits:
        items = parsed_by_split[split]
        keep_end = 0
        kept_rows = 0
        split_refs: list[tuple[int, int, bytes]] = []
        for pidx, offset, length, row in items:
            if pidx >= max_parent_idx:
                break
            _record_row_stats(
                row,
                counts=counts,
                tokens=tokens,
                sources=sources,
                grades=grades,
                modes=modes,
                q=q,
                joint=joint,
                accepted=accepted,
                group_splits=group_splits,
            )
            ref = SegmentRef(
                row["segment_id"],
                row["sample_id"],
                row["group_id"],
                split,
                f"{split}.jsonl",
                offset,
                length,
            )
            split_refs.append((pidx, offset, (canonical(asdict(ref)) + "\n").encode("utf-8")))
            keep_end = offset + length
            kept_rows += 1
        kept_refs_by_split.append(split_refs)
        file_path = out / f"{split}.jsonl"
        if file_path.is_file() and file_path.stat().st_size != keep_end:
            with file_path.open("r+b") as f:
                f.truncate(keep_end)
        elif not file_path.is_file() and kept_rows == 0:
            file_path.write_bytes(b"")

    with partial_path.open("wb") as idx_f:
        for _, _, line_bytes in heapq.merge(*kept_refs_by_split, key=lambda x: (x[0], x[1])):
            idx_f.write(line_bytes)

    return dict(
        completed_parents=max_parent_idx,
        prior_elapsed=0.0,
        counts=counts,
        rejected=rejected,
        grades=grades,
        sources=sources,
        modes=modes,
        tokens=tokens,
        q=q,
        joint=joint,
        accepted=accepted,
        group_splits=group_splits,
        recovered_without_checkpoint=True,
    )


def build_from_plan(
    plan: dict,
    out: Path,
    *,
    shifts: tuple[int, ...] = DEFAULT_SHIFTS,
    workers: int = 6,
    context: int = 1024,
    limit: int | None = None,
    resume: bool = False,
    checkpoint_every: int = 1000,
) -> dict:
    """Materialize pretrain-v2 dataset (`deepear-abc-corpus-v2`) from a validated plan."""
    out = out.resolve()
    if workers < 1 or context < 16 or context > 1024 or context % 16:
        raise ValueError("invalid workers/context")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be >= 1")
    if not shifts or 0 not in shifts or len(set(shifts)) != len(shifts) or any(type(s) is not int or not -6 <= s <= 6 for s in shifts):
        raise ValueError("invalid shifts")

    parents = list(plan["parents"])
    if limit is not None:
        # Keep all validation/test parents in small pilot runs plus up to `limit` train parents.
        val_test = [p for p in parents if p["split"] in ("validation", "test")]
        train_slice = [p for p in parents if p["split"] == "train"][:limit]
        parents = val_test + train_slice

    if resume:
        if not out.is_dir():
            raise FileNotFoundError(f"Cannot --resume missing output directory: {out}")
        recovered = _prepare_resume(out, plan, parents, shifts=shifts, context=context, limit=limit)
        completed_parents = recovered["completed_parents"]
        prior_elapsed = recovered["prior_elapsed"]
        counts = recovered["counts"]
        rejected = recovered["rejected"]
        grades = recovered["grades"]
        sources = recovered["sources"]
        modes = recovered["modes"]
        tokens = recovered["tokens"]
        q = recovered["q"]
        joint = recovered["joint"]
        accepted = recovered["accepted"]
        group_splits = recovered["group_splits"]
        recovered_without_checkpoint = recovered["recovered_without_checkpoint"]
        streams = {s: (out / f"{s}.jsonl").open("r+b") for s in ("train", "validation", "test")}
        for s_f in streams.values():
            s_f.seek(0, os.SEEK_END)
        idx_stream = (out / "index.partial.jsonl").open("r+b")
        idx_stream.seek(0, os.SEEK_END)
        print(
            canonical(
                dict(
                    stage="resumed",
                    completed_parents=completed_parents,
                    total=len(parents),
                    counts=dict(counts),
                    recovered_without_checkpoint=recovered_without_checkpoint,
                )
            ),
            flush=True,
        )
    else:
        if out.exists():
            raise FileExistsError(out)
        out.mkdir(parents=True)
        _save(out / "held-cross-split.json", plan["held_cross_split"])
        _save(out / "held-near-duplicate.json", plan["held_near_duplicate"])
        _save(out / "heldout-modal-r5.json", plan["reserved_holdouts"])
        _save(out / "plan-summary.json", plan["summary"])
        completed_parents = 0
        prior_elapsed = 0.0
        counts = Counter()
        rejected = Counter()
        grades = Counter()
        sources = Counter()
        modes = Counter()
        tokens = Counter()
        q = Counter()
        joint = Counter()
        accepted = set()
        group_splits = {}
        recovered_without_checkpoint = False
        streams = {s: (out / f"{s}.jsonl").open("xb") for s in ("train", "validation", "test")}
        idx_stream = (out / "index.partial.jsonl").open("xb")

    started = time.monotonic()

    def save_checkpoint(done_parents: int) -> None:
        for s_f in streams.values():
            s_f.flush()
        idx_stream.flush()
        _write_json_atomic(
            out / "build-state.json",
            dict(
                completed_parents=done_parents,
                total_parents=len(parents),
                shifts=list(shifts),
                context=context,
                limit=limit,
                elapsed_seconds=round(prior_elapsed + (time.monotonic() - started), 1),
                offsets={**{s: s_f.tell() for s, s_f in streams.items()}, "index_partial": idx_stream.tell()},
                counts=dict(counts),
                rejected=dict(rejected),
                grades=dict(grades),
                sources=dict(sources),
                modes=dict(modes),
                tokens=dict(tokens),
                q=dict(q),
                joint=dict(joint),
            ),
        )

    try:
        remaining = parents[completed_parents:]
        with ExitStack() as stack:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers)) if workers > 1 else None
            results = pool.map(_augment, ((p, shifts, context) for p in remaining), chunksize=16) if pool else map(_augment, ((p, shifts, context) for p in remaining))
            for number, (sid, rows, failures) in enumerate(results, completed_parents + 1):
                rejected.update(failures)
                for row in rows:
                    split = row["split"]
                    gid = row["group_id"]
                    encoded = (canonical(row) + "\n").encode("utf-8")
                    f = streams[split]
                    offset = f.tell()
                    f.write(encoded)
                    ref = SegmentRef(
                        row["segment_id"],
                        row["sample_id"],
                        gid,
                        split,
                        f"{split}.jsonl",
                        offset,
                        len(encoded),
                    )
                    idx_stream.write((canonical(asdict(ref)) + "\n").encode("utf-8"))
                    _record_row_stats(
                        row,
                        counts=counts,
                        tokens=tokens,
                        sources=sources,
                        grades=grades,
                        modes=modes,
                        q=q,
                        joint=joint,
                        accepted=accepted,
                        group_splits=group_splits,
                    )
                if number % checkpoint_every == 0:
                    save_checkpoint(number)
                if number % 2000 == 0 or number == len(parents):
                    for s in streams.values():
                        s.flush()
                    idx_stream.flush()
                    session_elapsed = max(0.1, time.monotonic() - started)
                    done_now = number - completed_parents
                    rate = done_now / session_elapsed
                    eta_min = (len(parents) - number) / max(rate, 1e-6) / 60.0
                    print(
                        canonical(
                            dict(
                                stage="augmented",
                                parents=number,
                                total=len(parents),
                                train_rows=counts["train"],
                                val_rows=counts["validation"],
                                test_rows=counts["test"],
                                parents_per_sec=round(rate, 1),
                                eta_minutes=round(eta_min, 1),
                            )
                        ),
                        flush=True,
                    )
        if not counts["train"] or not counts["validation"]:
            raise ValueError("empty train/validation after augmentation")
    finally:
        for s in streams.values():
            s.close()
        idx_stream.close()

    _write_index_from_partial(out / "index.partial.jsonl", out / "index.json")
    files = [f"{s}.jsonl" for s in ("train", "validation", "test")] + ["index.json"]
    release_id = out.name
    _save(
        out / "manifest.json",
        dict(
            format="deepear-abc-corpus-v2",
            standard=STANDARD,
            files=files,
            context=context,
            shifts=list(shifts),
            limit=limit,
            release_id=release_id,
        ),
    )
    report = dict(
        status="complete",
        format="deepear-abc-corpus-v2",
        standard=STANDARD,
        release_id=release_id,
        context=context,
        shifts=list(shifts),
        pilot_limit=limit,
        resumed=resume,
        recovered_without_checkpoint=recovered_without_checkpoint,
        plan_summary=plan["summary"],
        counts=dict(counts),
        supervised_tokens=dict(tokens),
        admitted_parents=dict(Counter(split for split, _ in accepted)),
        source_augmented_counts=dict(sources),
        declared_mode_augmented_counts=dict(modes),
        difficulty=dict(grades),
        tempo=dict(q),
        joint_PR_scale_no_holds=dict(joint),
        rejections=dict(rejected),
        training_started=False,
        elapsed_seconds=round(prior_elapsed + (time.monotonic() - started), 1),
    )
    _save(out / "report.json", report)
    (out / "build-state.json").unlink(missing_ok=True)
    (out / "index.partial.jsonl").unlink(missing_ok=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=ROOT / "data/unified-v041/classified.jsonl")
    ap.add_argument("--plan-out", type=Path, help="Save deduplicated pretrain-v2 plan JSON")
    ap.add_argument("--plan", type=Path, help="Build directly from saved plan JSON instead of re-planning")
    ap.add_argument("--plan-only", action="store_true", help="Only run planning/isolation/dedup and exit")
    ap.add_argument("--out", type=Path, help="Output pretrain-v2 dataset directory")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--near-duplicate", type=float, default=0.5)
    ap.add_argument("--chinese-holdout", type=int, default=30)
    ap.add_argument("--church-holdout", type=int, default=30)
    ap.add_argument("--r5-holdout", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--shifts", default=",".join(map(str, DEFAULT_SHIFTS)))
    ap.add_argument("--limit", type=int, default=None, help="Limit parents (for quick smoke/pilot builds)")
    ap.add_argument("--resume", action="store_true", help="Resume an interrupted build in --out")
    ap.add_argument("--checkpoint-every", type=int, default=1000, help="Checkpoint build state every N parents")
    args = ap.parse_args()

    if not args.plan_only and args.out is None:
        ap.error("--out is required unless --plan-only is set")

    if args.plan:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        print(canonical(dict(stage="loaded_plan", summary=plan["summary"])), flush=True)
    else:
        plan = build_plan(
            args.labels,
            workers=args.workers,
            near_duplicate=args.near_duplicate,
            chinese_holdout=args.chinese_holdout,
            church_holdout=args.church_holdout,
            r5_holdout=args.r5_holdout,
            seed=args.seed,
            limit=args.limit if args.plan_only else None,
        )
        print(canonical(dict(stage="plan_complete", summary=plan["summary"])), flush=True)
        if args.plan_out:
            args.plan_out.parent.mkdir(parents=True, exist_ok=True)
            _save(args.plan_out, plan)
            print(canonical(dict(stage="plan_saved", path=str(args.plan_out.resolve()))), flush=True)

    if args.plan_only:
        return

    shifts = tuple(map(int, args.shifts.split(",")))
    report = build_from_plan(
        plan,
        args.out,
        shifts=shifts,
        workers=args.workers,
        limit=args.limit,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
    )
    print(canonical(dict(stage="build_complete", counts=report["counts"], elapsed=report["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()

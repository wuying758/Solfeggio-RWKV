#!/usr/bin/env python3
"""Unify, deduplicate, and v0.4.1-annotate all existing single-voice ABC pools.

Reads (in priority order so held-out splits and curated pools take precedence):
  1. RWKV-7/data/joint-v041-r5/examples.jsonl (supplemental/rhythm5/fact/replay)
  2. RWKV-7/data/pretrain-v1/{validation,test,train}.jsonl (shift=0 parents)
  3. data/processed/*.jsonl (original 10-source ABCs with native keys)
  4. data/raw/deep-ear-handoff/handoff/v-yidiao/score-grade/C/*.jsonl (20 sources)
  5. data/handoff-full-2026-09-26/handoff/v-yidiao/score-grade/C/*.jsonl (22 sources)

Outputs to new/data/unified-v041/:
  - classified.jsonl: deduplicated melodies passing dual-gradient-v0.4.1
  - uncovered.jsonl: deduplicated parseable melodies outside v0.4.1 rubric
  - summary.json: complete source, status, P/R, and modal coverage breakdown
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WQ_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "source"))

from solfege.generation.conditions import FACT_MODES
from solfege.notation.events import ABCEventTokenizer
from solfege.notation.parser import analyze_abc
from solfege.notation.tonality import MODES
from solfege.rules.score import STANDARD, label_score
from solfege.training.pretrain.corpus import canonical, fingerprint, normalize

PC_NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_TOK = None


def _tok() -> ABCEventTokenizer:
    global _TOK
    if _TOK is None:
        _TOK = ABCEventTokenizer()
    return _TOK


def _compatible_fact_modes(parsed: dict) -> list[str]:
    notes = [n for n in parsed["notation_notes"] if n["pitch"] is not None]
    main = [n for n in notes if not n["grace"]]
    if not main:
        return []
    pcs = {n["pitch"] % 12 for n in notes}
    last_pc = main[-1]["pitch"] % 12
    tonic = PC_NAMES[last_pc]
    matched = []
    for mode in sorted(FACT_MODES):
        allowed = {(last_pc + offset) % 12 for offset in MODES[mode][1]}
        if pcs <= allowed:
            matched.append(f"{mode}:{tonic}")
    return matched


def _compact_label(lbl: dict) -> dict:
    return {
        k: lbl.get(k)
        for k in (
            "standard",
            "status",
            "pitch",
            "pitch_peak",
            "rhythm",
            "rhythm_peak",
            "level",
            "holds",
            "tonality",
            "length",
            "meter",
            "tempo",
            "reason",
        )
        if lbl.get(k) is not None or k in ("pitch", "rhythm", "holds")
    }


def _process_item(job: tuple) -> tuple:
    pool_name, source, source_id, group_id, split, is_orig_end, abc_raw, fast_pretrain = job
    if not isinstance(abc_raw, str) or not abc_raw.strip():
        return ("reject", pool_name, source, "empty")
    try:
        abc = abc_raw if fast_pretrain else normalize(abc_raw)
    except (ValueError, TypeError) as exc:
        return ("reject", pool_name, source, f"lex_error:{str(exc).split(':')[0][:60]}")

    lbl = fast_pretrain if fast_pretrain else label_score(abc)
    status = lbl["status"]
    if status in ("invalid", "unsupported"):
        reason = (lbl.get("reason") or status).split(":")[0][:60]
        return ("reject", pool_name, source, f"{status}:{reason}")

    try:
        parsed = analyze_abc(abc)
        notes = [n for n in parsed["notation_notes"] if n["pitch"] is not None]
        if not notes:
            return ("reject", pool_name, source, "no_pitched_notes")
        fp = fingerprint(parsed)
    except (ValueError, TypeError, StopIteration) as exc:
        return ("reject", pool_name, source, f"parse_error:{str(exc).split(':')[0][:60]}")

    fp_digest = hashlib.blake2b(fp.encode("utf-8"), digest_size=16).hexdigest()
    token_len = len(_tok().encode(abc)) if status == "classified" else None
    compat = _compatible_fact_modes(parsed) if status == "classified" else []

    record = dict(
        id=f"{source}:{source_id}",
        pool=pool_name,
        source=source,
        source_id=source_id,
        group_id=group_id,
        split=split,
        is_original_end=bool(is_orig_end),
        fp=fp_digest,
        token_len=token_len,
        label=_compact_label(lbl),
        compatible_modes=compat,
        abc=abc,
    )
    return (status, pool_name, source, record)


def _iter_file_groups(
    completed: set[str],
    seen_raw: set[bytes],
    limit_per_file: int | None = None,
):
    def unseen(abc_text: str) -> bool:
        if not isinstance(abc_text, str) or not abc_text.strip():
            return False
        h = hashlib.blake2b(abc_text.strip().encode("utf-8", "ignore"), digest_size=16).digest()
        if h in seen_raw:
            return False
        seen_raw.add(h)
        return True

    # 1. Curated & held-out items from joint-v041-r5 via index.json (validation/test before train)
    joint_dir = WQ_ROOT / "RWKV-7/data/joint-v041-r5"
    joint_index = joint_dir / "index.json"
    if joint_index.is_file() and "joint_v041-r5" not in completed:
        entries = json.loads(joint_index.read_bytes())
        split_rank = {"validation": 0, "test": 1, "train": 2}
        entries = sorted(entries, key=lambda e: split_rank.get(e["ref"]["split"], 3))
        jobs = []
        with (joint_dir / "examples.jsonl").open("rb") as f:
            for e in entries:
                pool = e.get("pool", "joint")
                ref = e["ref"]
                split = ref["split"]
                if pool == "replay" and split == "train":
                    continue
                f.seek(ref["byte_offset"])
                row = json.loads(f.read(ref["byte_length"]))
                ex = row["example"]
                if not unseen(ex["source_abc"]):
                    continue
                src = ex["provenance"]["sample_id"].split(":", 1)[0]
                if src.startswith("vy_"):
                    src = "deep_ear_fact"
                jobs.append((
                    f"joint_{pool}",
                    src,
                    row["sample_id"],
                    row["group_id"],
                    split,
                    bool(ex.get("is_original_end", True)),
                    ex["source_abc"],
                    None,
                ))
                if limit_per_file and len(jobs) >= limit_per_file:
                    break
        yield "joint_v041-r5", jobs

    # 2. pretrain-v1 (validation -> test -> train shift=0)
    pretrain_dir = WQ_ROOT / "RWKV-7/data/pretrain-v1"
    for split in ("validation", "test", "train"):
        tag = f"pretrain_v1:{split}"
        p = pretrain_dir / f"{split}.jsonl"
        if not p.is_file() or tag in completed:
            continue
        jobs = []
        with p.open("rb") as f:
            for raw_line in f:
                if split == "train" and b'"shift":0' not in raw_line:
                    continue
                row = json.loads(raw_line)
                if split == "train" and row.get("shift", 0) != 0:
                    continue
                abc = row["training_abc"][len(row["prefix"]) :]
                if not unseen(abc):
                    continue
                jobs.append((
                    "pretrain_v1",
                    row["source"],
                    row["source_id"],
                    row["group_id"],
                    split,
                    bool(row.get("is_original_end", True)),
                    abc,
                    row["label"],
                ))
                if limit_per_file and len(jobs) >= limit_per_file:
                    break
        yield tag, jobs

    # 3. data/processed/*.jsonl (native keys)
    proc_dir = WQ_ROOT / "data/processed"
    if proc_dir.is_dir():
        for p in sorted(proc_dir.glob("*.jsonl")):
            tag = f"processed:{p.stem}"
            if tag in completed:
                continue
            src = p.stem
            jobs = []
            with p.open("rb") as f:
                for idx, raw_line in enumerate(f):
                    row = json.loads(raw_line)
                    sid = str(row.get("id", f"{src}_{idx}"))
                    abc = row.get("abc", "")
                    if not unseen(abc):
                        continue
                    jobs.append(("processed", src, sid, f"{src}:{sid}", "candidate", True, abc, None))
                    if limit_per_file and len(jobs) >= limit_per_file:
                        break
            yield tag, jobs

    # 4. deep-ear-handoff v-yidiao C/ (clean upstream conversion)
    de_dir = WQ_ROOT / "data/raw/deep-ear-handoff/handoff/v-yidiao/score-grade/C"
    if de_dir.is_dir():
        for p in sorted(de_dir.glob("*.jsonl")):
            tag = f"deep_ear:{p.name}"
            if p.stat().st_size == 0 or tag in completed:
                continue
            stem = p.stem
            fallback_src = stem.split("-")[1] if stem.startswith("repair-") else stem.split("-")[0]
            jobs = []
            with p.open("rb") as f:
                for idx, raw_line in enumerate(f):
                    row = json.loads(raw_line)
                    src = row.get("collection") or row.get("source") or fallback_src
                    sid = str(row.get("id", f"{stem}_{idx}"))
                    gid = str(row.get("score_id") or sid)
                    abc = row.get("abc", "")
                    if not unseen(abc):
                        continue
                    jobs.append(("deep_ear_handoff", src, sid, f"{src}:{gid}", "candidate", True, abc, None))
                    if limit_per_file and len(jobs) >= limit_per_file:
                        break
            yield tag, jobs

    # 5. handoff-full-2026-09-26 v-yidiao C/ (local 22-source full conversion)
    hf_dir = WQ_ROOT / "data/handoff-full-2026-09-26/handoff/v-yidiao/score-grade/C"
    if hf_dir.is_dir():
        for p in sorted(hf_dir.glob("*.jsonl")):
            tag = f"handoff_full:{p.name}"
            if p.stat().st_size == 0 or tag in completed:
                continue
            stem = p.stem
            fallback_src = stem.split("-")[0]
            jobs = []
            with p.open("rb") as f:
                for idx, raw_line in enumerate(f):
                    row = json.loads(raw_line)
                    src = row.get("source") or row.get("collection") or fallback_src
                    sid = str(row.get("id", f"{stem}_{idx}"))
                    gid = str(row.get("score_id") or sid)
                    abc = row.get("abc", "")
                    if not unseen(abc):
                        continue
                    jobs.append(("handoff_full", src, sid, f"{src}:{gid}", "candidate", True, abc, None))
                    if limit_per_file and len(jobs) >= limit_per_file:
                        break
            yield tag, jobs


def _batched(iterable, size: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/unified-v041")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-per-file", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Resume from existing classified/uncovered JSONLs and completed_files.txt")
    args = ap.parse_args()

    out = args.out.resolve()
    if args.resume:
        if not out.is_dir():
            raise FileNotFoundError(f"Cannot resume; directory does not exist: {out}")
    else:
        if out.exists():
            raise FileExistsError(f"Output directory already exists: {out}")
        out.mkdir(parents=True)

    started = time.monotonic()
    seen_fp: set[bytes] = set()
    seen_raw: set[bytes] = set()
    completed_files: set[str] = set()
    pool_stats = defaultdict(Counter)
    source_stats = defaultdict(Counter)
    reject_reasons = Counter()

    classified_count = 0
    uncovered_count = 0
    dup_count = 0
    total_scanned = 0

    p_dist = Counter()
    r_dist = Counter()
    pr_dist = Counter()
    mode_dist = Counter()
    compat_dist = Counter()
    meter_dist = Counter()
    bars_dist = Counter()
    split_dist = Counter()
    within_1024 = 0
    no_holds_scale_ok = 0

    def record_valid(kind: str, rec: dict) -> None:
        nonlocal classified_count, uncovered_count, within_1024, no_holds_scale_ok
        pool_stats[rec["pool"]][f"unique_{kind}"] += 1
        source_stats[rec["source"]][f"unique_{kind}"] += 1
        split_dist[rec["split"]] += 1
        if kind == "classified":
            classified_count += 1
            lbl = rec["label"]
            p, r = lbl["pitch"], lbl["rhythm"]
            p_dist[p] += 1
            r_dist[r] += 1
            pr_dist[f"P{p}R{r}"] += 1
            mode_dist[lbl["tonality"]["mode"]] += 1
            for cm in rec["compatible_modes"]:
                compat_dist[cm.split(":", 1)[0]] += 1
            meter_dist[lbl["meter"]["initial"]] += 1
            bars = lbl["length"]["target_bars"]
            bars_dist["4/8/16" if bars in (4, 8, 16) else "other"] += 1
            if (rec.get("token_len") or 9999) <= 1024:
                within_1024 += 1
            if not lbl["holds"] and lbl["tonality"]["scale_compatible"] is True:
                no_holds_scale_ok += 1
        else:
            uncovered_count += 1

    cls_path = out / "classified.jsonl"
    unc_path = out / "uncovered.jsonl"
    done_path = out / "completed_files.txt"

    if args.resume:
        if done_path.is_file():
            completed_files = {line.strip() for line in done_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        for kind, path in (("classified", cls_path), ("uncovered", unc_path)):
            if not path.is_file():
                continue
            valid_lines = []
            with path.open("rb") as rf:
                for raw in rf:
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    valid_lines.append(raw)
                    seen_fp.add(bytes.fromhex(rec["fp"]))
                    seen_raw.add(hashlib.blake2b(rec["abc"].strip().encode("utf-8", "ignore"), digest_size=16).digest())
                    record_valid(kind, rec)
            if valid_lines and path.stat().st_size != sum(len(x) for x in valid_lines):
                path.write_bytes(b"".join(valid_lines))
        print(
            canonical(
                dict(
                    stage="resumed",
                    existing_classified=classified_count,
                    existing_uncovered=uncovered_count,
                    completed_files=len(completed_files),
                )
            ),
            flush=True,
        )

    open_mode = "a" if args.resume else "w"
    with (
        cls_path.open(open_mode, encoding="utf-8") as cls_f,
        unc_path.open(open_mode, encoding="utf-8") as unc_f,
        done_path.open(open_mode, encoding="utf-8") as done_f,
        ProcessPoolExecutor(max_workers=args.workers) as executor,
    ):
        for tag, jobs in _iter_file_groups(completed_files, seen_raw, args.limit_per_file):
            for batch in _batched(jobs, 4096):
                for res in executor.map(_process_item, batch, chunksize=64):
                    total_scanned += 1
                    kind, pool_name, source = res[0], res[1], res[2]
                    pool_stats[pool_name]["scanned"] += 1
                    source_stats[source]["scanned"] += 1

                    if kind == "reject":
                        pool_stats[pool_name]["rejected"] += 1
                        source_stats[source]["rejected"] += 1
                        reject_reasons[f"{source}:{res[3]}"] += 1
                        continue

                    rec = res[3]
                    fp = bytes.fromhex(rec["fp"])
                    if fp in seen_fp:
                        dup_count += 1
                        pool_stats[pool_name]["duplicate"] += 1
                        source_stats[source]["duplicate"] += 1
                        continue

                    seen_fp.add(fp)
                    record_valid(kind, rec)
                    (cls_f if kind == "classified" else unc_f).write(canonical(rec) + "\n")

            cls_f.flush()
            unc_f.flush()
            done_f.write(tag + "\n")
            done_f.flush()
            if total_scanned % 25000 < 4096 or tag.startswith(("joint", "pretrain", "processed")):
                print(
                    canonical(
                        dict(
                            tag=tag,
                            scanned=total_scanned,
                            classified=classified_count,
                            uncovered=uncovered_count,
                            duplicates=dup_count,
                            elapsed=round(time.monotonic() - started, 1),
                        )
                    ),
                    flush=True,
                )

    summary = dict(
        standard=STANDARD,
        elapsed_seconds=round(time.monotonic() - started, 1),
        total_scanned=total_scanned,
        unique_classified=classified_count,
        unique_uncovered=uncovered_count,
        duplicates_dropped=dup_count,
        classified_within_1024_tokens=within_1024,
        classified_no_holds_scale_compatible=no_holds_scale_ok,
        splits=dict(split_dist),
        pitch_distribution={str(k): p_dist[k] for k in sorted(p_dist)},
        rhythm_distribution={str(k): r_dist[k] for k in sorted(r_dist)},
        pr_matrix=dict(sorted(pr_dist.items())),
        declared_modes=dict(mode_dist.most_common()),
        compatible_fact_modes=dict(compat_dist.most_common()),
        top_meters=dict(meter_dist.most_common(15)),
        bar_buckets=dict(bars_dist),
        by_pool={k: dict(v) for k, v in sorted(pool_stats.items())},
        by_source={k: dict(v) for k, v in sorted(source_stats.items())},
        top_reject_reasons=dict(reject_reasons.most_common(40)),
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(canonical(dict(status="complete", unique_classified=classified_count, unique_uncovered=uncovered_count, elapsed=summary["elapsed_seconds"])))


if __name__ == "__main__":
    main()

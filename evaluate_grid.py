#!/usr/bin/env python3
"""Difficulty-control grid: every P x R level in two keys, many seeds, paired across checkpoints."""

import argparse
import random
import statistics
from collections import defaultdict
from pathlib import Path

from evaluate import assess
from generate import decode_sample, request_prompt, sample
from solfege.training.io import canonical, write
from solfege.rules.score import STANDARD

KEYS = (("C", "major"), ("A", "natural_minor"))


def requests(seeds):
    for seed in seeds:
        for tonic, mode in KEYS:
            for p in range(1, 6):
                for r in range(1, 6):
                    conditions = dict(v=2, task="declared", key_evidence="declared", P=p, R=r,
                                      tonic=tonic, mode=mode, scale=True, B=8, M="4/4", Q="*")
                    yield dict(id=f"{tonic}-{mode}-P{p}R{r}-s{seed}", seed=seed, conditions=conditions)


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2
        i = j + 1
    return result


def spearman(x, y):
    try:
        return statistics.correlation(ranks(x), ranks(y))
    except statistics.StatisticsError:
        return None


def axis_summary(rows, axis):
    scored = [(r["conditions"][axis], r["checks"]["actual_" + axis]) for r in rows
              if r["checks"].get("actual_" + axis) is not None]
    errors = [actual - wanted for wanted, actual in scored]
    levels = defaultdict(list)
    for wanted, actual in scored:
        levels[wanted].append(actual)
    return dict(
        scored=len(scored), hits=sum(r["checks"].get(axis) is True for r in rows),
        mae=statistics.mean(abs(e) for e in errors) if errors else None,
        bias=statistics.mean(errors) if errors else None,
        spearman=spearman([w for w, _ in scored], [a for _, a in scored]),
        level_mean={k: round(statistics.mean(v), 2) for k, v in sorted(levels.items())})


def summarize(rows):
    flags = ("structure", "B", "M", "declared_key", "sustained_final_tonic", "all_conditions")
    result = dict(requests=len(rows), P=axis_summary(rows, "P"), R=axis_summary(rows, "R"),
                  both=sum(r["checks"].get("P") is True and r["checks"].get("R") is True for r in rows),
                  **{k: sum(r["checks"].get(k) is True for r in rows) for k in flags})
    for axis in "PR":
        key = axis + "_peak_within_limit"
        if any(key in row["checks"] for row in rows):
            result[key] = sum(row["checks"].get(key) is True for row in rows)
    return result


def bootstrap(pairs, statistic, draws=2000):
    """95% percentile interval of statistic(sample) over resampled (a, b) pairs."""
    rng = random.Random(0)
    values = sorted(statistic([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(draws))
    return values[int(draws * 0.025)], values[int(draws * 0.975)]


def compare(base, other):
    """Paired differences other - base, resampled over requests."""
    base = {r["id"]: r for r in base}
    other = {r["id"]: r for r in other}
    ids = sorted(base.keys() & other.keys())
    result = {}
    for axis in "PR":
        hit = [(base[i]["checks"].get(axis) is True, other[i]["checks"].get(axis) is True) for i in ids]
        both = [i for i in ids if base[i]["checks"].get("actual_" + axis) is not None
                and other[i]["checks"].get("actual_" + axis) is not None]
        err = [(abs(base[i]["checks"]["actual_" + axis] - base[i]["conditions"][axis]),
                abs(other[i]["checks"]["actual_" + axis] - other[i]["conditions"][axis])) for i in both]
        diffs = dict(hit_rate=(hit, lambda s: statistics.mean(b - a for a, b in s)),
                     mae=(err, lambda s: statistics.mean(b - a for a, b in s)))
        result[axis] = {name: dict(diff=round(fn(pairs), 4),
                                   ci95=[round(v, 4) for v in bootstrap(pairs, fn)])
                        for name, (pairs, fn) in diffs.items() if pairs}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs="+", required=True, metavar="LABEL=PATH",
                        help="First checkpoint is the baseline for paired comparison")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 109)))
    parser.add_argument("--max-pitch-peak", type=int, choices=range(1, 6))
    parser.add_argument("--max-rhythm-peak", type=int, choices=range(1, 6))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    checkpoints = dict(item.split("=", 1) for item in args.checkpoint)
    if len(checkpoints) != len(args.checkpoint):
        parser.error("checkpoint labels must be unique and written LABEL=PATH")
    from solfege.generation.recurrent import RecurrentRWKV
    matrix = list(requests(args.seeds))
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for label, path in checkpoints.items():
        network = RecurrentRWKV(Path(path), device=args.device)
        results[label] = []
        with (args.out / f"{label}.jsonl").open("w", encoding="utf-8") as stream:
            for number, request in enumerate(matrix, 1):
                c = request["conditions"]
                ids, termination = sample(network, request_prompt(c), seed=request["seed"])
                try:
                    abc, _ = decode_sample(ids, termination)
                    checks = assess(abc, termination, c, max_pitch_peak=args.max_pitch_peak,
                                    max_rhythm_peak=args.max_rhythm_peak)
                except ValueError as error:
                    abc, checks = None, dict(structure=False, all_conditions=False, error=str(error))
                row = dict(request, termination=termination, checks=checks, abc=abc)
                results[label].append(row)
                stream.write(canonical(row) + "\n"); stream.flush()
                if number % 50 == 0:
                    print(canonical(dict(checkpoint=label, done=number, of=len(matrix))), flush=True)
        del network
    labels = list(checkpoints)
    summary = dict(checkpoints=checkpoints, seeds=args.seeds, requests=len(matrix),
                   temperature=0.8, max_new_tokens=850, standard=STANDARD,
                   peak_limits=dict(P=args.max_pitch_peak, R=args.max_rhythm_peak),
                   results={k: summarize(v) for k, v in results.items()},
                   versus_baseline={k: compare(results[labels[0]], results[k]) for k in labels[1:]})
    write(args.out / "summary.json", summary)
    print(canonical(summary))


if __name__ == "__main__":
    main()

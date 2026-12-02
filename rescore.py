#!/usr/bin/env python3
"""Reassess saved evaluate/evaluate_grid ABC samples without loading a model."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evaluate import assess
from evaluate_grid import compare, summarize
from solfege.rules.score import STANDARD
from solfege.training.io import canonical, write


def rescore_row(row, *, max_pitch_peak=None, max_rhythm_peak=None):
    if row.get("abc") is None:
        checks = dict(structure=False, all_conditions=False,
                      error=row["checks"].get("error", "no decoded ABC"))
        for axis, limit in (("P", max_pitch_peak), ("R", max_rhythm_peak)):
            if limit is not None:
                checks[axis + "_peak_within_limit"] = False
    else:
        checks = assess(row["abc"], row["termination"], row["conditions"],
                        max_pitch_peak=max_pitch_peak, max_rhythm_peak=max_rhythm_peak)
    return dict(row, previous_checks=row["checks"], checks=checks, standard=STANDARD)


def rescore(source, out, *, max_pitch_peak=None, max_rhythm_peak=None):
    source, out = Path(source), Path(out)
    metadata = json.loads((source / "summary.json").read_text())
    labels = list(metadata["checkpoints"]) if "checkpoints" in metadata else ["samples"]
    out.mkdir(parents=True, exist_ok=False)
    results, transitions = {}, {}
    for name in labels:
        rows = []
        migration = {axis: Counter() for axis in ("P", "R")}
        with (source / f"{name}.jsonl").open() as stream, (out / f"{name}.jsonl").open("w") as dest:
            for line in stream:
                row = rescore_row(json.loads(line), max_pitch_peak=max_pitch_peak,
                                  max_rhythm_peak=max_rhythm_peak)
                rows.append(row)
                dest.write(canonical(row) + "\n")
                for axis in migration:
                    field = "actual_" + axis
                    migration[axis][f"{row['previous_checks'].get(field)}->{row['checks'].get(field)}"] += 1
        results[name] = rows
        transitions[name] = {axis: dict(counts) for axis, counts in migration.items()}
    summary = dict(standard=STANDARD, source=str(source.resolve()),
                   source_standard=metadata.get("standard"), source_metadata=metadata,
                   peak_limits=dict(P=max_pitch_peak, R=max_rhythm_peak),
                   results={name: summarize(rows) for name, rows in results.items()},
                   transitions=transitions,
                   versus_baseline={name: compare(results[labels[0]], results[name]) for name in labels[1:]})
    write(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-pitch-peak", type=int, choices=range(1, 6))
    parser.add_argument("--max-rhythm-peak", type=int, choices=range(1, 6))
    args = parser.parse_args()
    result = rescore(args.source, args.out, max_pitch_peak=args.max_pitch_peak,
                     max_rhythm_peak=args.max_rhythm_peak)
    print(canonical(result))


if __name__ == "__main__":
    main()

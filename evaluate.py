#!/usr/bin/env python3
"""Compare checkpoints on fixed difficulty and modal requests (61 by default)."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

from generate import decode_sample, request_prompt, sample
from solfege.generation.conditions import FACT_MODES
from solfege.notation.parser import analyze_abc, meter_capacity
from solfege.notation.tonality import info
from solfege.rules.score import STANDARD, _pitch, label_score
from solfege.training.io import canonical, write


def requests(seeds=(11, 22, 33)):
    pairs = [(n, n, seed) for n in range(1, 6) for seed in seeds] + [(1, 3, seeds[0]), (3, 1, seeds[0])]
    rows = [(tonic, mode, p, r, seed) for p, r, seed in pairs
            for tonic, mode in (("C", "major"), ("A", "natural_minor"))]
    rows += [(t, m, 3, 3, seed) for t, m in (("C", "gong"), ("D", "shang"), ("E", "jue"),
             ("G", "zhi"), ("A", "yu"), ("D", "dorian"), ("E", "phrygian"),
             ("F", "lydian"), ("G", "mixolydian")) for seed in seeds]
    for tonic, mode, p, r, seed in rows:
        fact = mode in FACT_MODES
        conditions = dict(v=2, task="scale_last_pitch" if fact else "declared",
                          key_evidence="scale_compatibility" if fact else "declared",
                          P=p, R=r, tonic=tonic, mode=mode, scale=True, B=8, M="4/4", Q="*")
        if fact:
            conditions["ending_pitch"] = tonic
        yield dict(id=f"{tonic}-{mode}-P{p}R{r}-s{seed}", seed=seed, conditions=conditions)


def assess(abc, termination, conditions, *, max_pitch_peak=None, max_rhythm_peak=None):
    """Grade matching and optional skill ceilings; ceilings do not alter the prompt."""
    for ceiling in (max_pitch_peak, max_rhythm_peak):
        if ceiling is not None and (type(ceiling) is not int or not 1 <= ceiling <= 5):
            raise ValueError("peak ceilings must be integers from 1 to 5")
    result = dict(structure=False, P=False, R=False, B=False, M=False,
                  scale=False, tonic_ending=False, sustained_final_tonic=False, all_conditions=False)
    for axis, ceiling in (("P", max_pitch_peak), ("R", max_rhythm_peak)):
        if ceiling is not None:
            result[axis + "_peak_within_limit"] = False
    if conditions["task"] == "declared":
        result["declared_key"] = False
    try:
        parsed = analyze_abc(abc)
        label = label_score(abc)
        target = {**parsed, "melody": {**parsed["melody"], "key": conditions["tonic"], "mode": conditions["mode"]}}
        pitch, pitch_evidence, _, _, holds = _pitch(target)
        pitch_peak = next((e["peak"] for e in pitch_evidence if e["skill"] == "interval_profile"), pitch)
        tonic, allowed, _, _ = info(conditions["tonic"], conditions["mode"])
        notes = [n for n in parsed["notation_notes"] if n["pitch"] is not None]
        main = [n for n in notes if not n["grace"]]
        ending = bool(main and main[-1]["pitch"] % 12 == tonic)
        result.update(structure=termination == "eos", P=pitch == conditions["P"] and not holds,
                      R=label["rhythm"] == conditions["R"], B=label["length"]["target_bars"] == conditions["B"],
                      M=label["meter"]["sequence"] == [conditions["M"]],
                      scale=bool(main) and all(n["pitch"] % 12 in allowed for n in notes),
                      tonic_ending=ending, actual_P=pitch, actual_R=label["rhythm"],
                      actual_P_peak=pitch_peak, actual_R_peak=label["rhythm_peak"],
                      sustained_final_tonic=bool(ending and Fraction(main[-1]["duration_quarters"])
                                                >= meter_capacity(conditions["M"]) / 2))
        if "declared_key" in result:
            actual = label["tonality"]
            result["declared_key"] = bool(actual["tonic"] and actual["mode"] == conditions["mode"]
                                          and info(actual["tonic"], actual["mode"])[0] == tonic)
        required = ["structure", "P", "R", "B", "M", "scale"]
        for axis, ceiling, valid in (("P", max_pitch_peak, pitch is not None and not holds),
                                     ("R", max_rhythm_peak, label["rhythm"] is not None)):
            if ceiling is not None:
                key = axis + "_peak_within_limit"
                result[key] = bool(valid and result["actual_" + axis + "_peak"] <= ceiling)
                required.append(key)
        result["all_conditions"] = (not label["holds"] and result.get("declared_key", True)
                                   and all(result[k] for k in required)) and (
            conditions["task"] == "declared" or ending)
    except (ValueError, TypeError, OverflowError) as error:
        result["error"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N requests")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--max-pitch-peak", type=int, choices=range(1, 6))
    parser.add_argument("--max-rhythm-peak", type=int, choices=range(1, 6))
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    from solfege.generation.recurrent import RecurrentRWKV
    network = RecurrentRWKV(args.checkpoint, device=args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    matrix = list(requests(args.seeds))[:args.limit]
    counts = Counter()
    by_mode = {}
    with (args.out / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for request in matrix:
            c = request["conditions"]
            ids, termination = sample(network, request_prompt(c), seed=request["seed"])
            try:
                abc, unfinished = decode_sample(ids, termination)
                checks = assess(abc, termination, c, max_pitch_peak=args.max_pitch_peak,
                                max_rhythm_peak=args.max_rhythm_peak)
                (args.out / (request["id"] + ".abc")).write_text(abc, encoding="utf-8")
            except ValueError as error:
                abc, unfinished = None, None
                checks = dict(structure=False, all_conditions=False, error=str(error))
            row = dict(request, termination=termination, unfinished_event_tokens=unfinished,
                       checks=checks, abc=abc, token_ids=ids)
            stream.write(canonical(row) + "\n"); stream.flush()
            mode = by_mode.setdefault(c["mode"], Counter())
            for counter in (counts, mode):
                counter["total"] += 1
                counter.update({k: int(v) for k, v in checks.items() if type(v) is bool})
            print(canonical(dict(id=request["id"], termination=termination, checks=checks)), flush=True)
    summary = dict(checkpoint=str(args.checkpoint.resolve()), requests=len(matrix),
                   declared_requests=sum(r["conditions"]["task"] == "declared" for r in matrix),
                   seeds=args.seeds,
                   protocol="joint-v2", modal_header="provided", temperature=0.8,
                   max_new_tokens=850, counts=dict(counts), by_mode=by_mode,
                   standard=STANDARD, peak_limits=dict(P=args.max_pitch_peak, R=args.max_rhythm_peak))
    write(args.out / "summary.json", summary)
    print(canonical(summary))


if __name__ == "__main__":
    main()

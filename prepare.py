#!/usr/bin/env python3
"""Prepare pretraining or fine-tuning datasets."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("pretrain")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int)
    p = sub.add_parser("continue")
    p.add_argument("--corpus", type=Path, default=ROOT / "data/pretrain-v1")
    p.add_argument("--tonal", type=Path, default=ROOT / "data/tonal")
    p.add_argument("--target-protocol", choices=("corpus-v1", "joint-v2"), default="corpus-v1")
    p = sub.add_parser("conditional")
    p.add_argument("--corpus", type=Path, default=ROOT / "data/pretrain-v1")
    p = sub.add_parser("joint")
    p.add_argument("--source", type=Path, default=ROOT / "data/joint")
    p.add_argument("--phrases-per-pair", type=int, default=128)
    p = sub.add_parser("tonal")
    p.add_argument("--source", type=Path, default=ROOT / "data/joint")
    p = sub.add_parser("relabel-joint", help="Rebuild existing joint labels, conditions, tokens and index")
    p.add_argument("--source", type=Path, default=ROOT / "data/joint")
    p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("relabel-pretrain", help="Rebuild a pretraining release under the current scorer and drop held-out near-duplicates")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--near-duplicate", type=float, default=0.5)
    p = sub.add_parser("r5-candidates", help="Build review-only R5 arrangements from training groups")
    p.add_argument("--source", type=Path, default=ROOT / "data/joint-v041-r5")
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--seed", type=int, default=20261104)
    p.add_argument("--max-pitch-peak", type=int, choices=range(1,6), default=3)
    p = sub.add_parser("import-r5", help="Publish explicitly reviewed R5 candidates into a new joint release")
    p.add_argument("--source", type=Path, default=ROOT / "data/joint-v041-r5")
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--reviews", type=Path, required=True)
    for child in sub.choices.values():
        child.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    if stage == "pretrain":
        from solfege.training.pretrain.build import build
        result = build(**args)
    elif stage == "continue":
        from solfege.training.pretrain.continuation import prepare
        result = prepare(**args)
    elif stage == "conditional":
        from solfege.training.conditional.selection import build_selection
        result = build_selection(**args)
    elif stage == "joint":
        from solfege.training.adaptation_data import prepare
        result = prepare(**args)
    elif stage == "r5-candidates":
        from solfege.training.rhythm_candidates import build_candidates
        result = build_candidates(**args)
    elif stage == "import-r5":
        from solfege.training.rhythm_supplement import publish_reviewed
        result = publish_reviewed(**args)
    elif stage == "relabel-pretrain":
        from solfege.training.pretrain.relabel import rebuild_pretrain
        result = rebuild_pretrain(args["source"], args["out"], workers=args["workers"], near_duplicate=args["near_duplicate"])
    elif stage == "relabel-joint":
        from solfege.training.relabel import rebuild_joint
        result = rebuild_joint(**args)
    else:
        from solfege.training.tonal.release import publish_tonal
        result = publish_tonal(args["source"], args["out"])
    from solfege.training.io import canonical
    print(canonical(result))


if __name__ == "__main__":
    main()

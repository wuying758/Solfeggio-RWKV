#!/usr/bin/env python3
"""Train or fine-tune RWKV-7 using the local Linux environment."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "conditional", "joint", "tonal"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/pretrain-v1")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--source", type=Path, help="Start a new training branch from model weights")
    checkpoint.add_argument("--resume", type=Path, help="Restore model, optimizer, random and sampler states")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=ROOT / ".cache/cuda")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--validation-limit", type=int, help="Limit samples per validation role for a quick check")
    args = parser.parse_args()
    if args.validation_limit is not None and args.validation_limit < 1:
        parser.error("validation-limit must be positive")

    import torch
    from solfege.training.core.backend import build_model
    from solfege.training.core.schema import config_from_dict, validate_config
    from solfege.training.engine import train_loop
    from solfege.training.io import canonical, read
    from solfege.training.streams import make_stream

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("RWKV-7 training requires BF16 support")
    config = config_from_dict(read(args.config or ROOT / "configs" / f"{args.stage}.json"))
    validate_config(config)
    data = args.data or ROOT / "data" / {"pretrain": "pretrain-v1", "joint": "joint-v041-r5"}.get(args.stage, args.stage)
    stream = make_stream(args.stage, data, config.seed, corpus=args.corpus)
    if args.resume:
        source = None
    else:
        source = args.source
        if source is None and args.stage != "pretrain":
            name = "pretrain25000.pt" if args.stage == "conditional" else "joint500.pt"
            source = ROOT / "models" / name
    if source is not None and not source.is_file():
        raise FileNotFoundError(source)
    model = build_model(config.model, seed=config.seed, build_dir=args.build_dir,
                        initialize=source is None and args.resume is None)
    result = train_loop(config, stream, model, args.out, stage=args.stage, device="cuda",
                        source=source, resume=args.resume, stop_after=args.stop_after,
                        validation_limit=args.validation_limit)
    print(canonical(result))


if __name__ == "__main__":
    main()

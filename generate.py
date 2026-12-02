#!/usr/bin/env python3
"""Generate an ABC melody from an RWKV-7 checkpoint."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))


def request_prompt(conditions):
    from solfege.generation.conditions import condition_prefix
    from solfege.training.tonal.notation import target_header
    return condition_prefix(conditions) + (target_header(conditions)
           if conditions["task"] == "scale_last_pitch" else "")


def sample(network, prompt, *, seed=42, temperature=0.8, max_new_tokens=850):
    import torch
    from solfege.notation.events import ABCEventTokenizer
    tokenizer = ABCEventTokenizer()
    ids = tokenizer.encode(prompt)[:-1]
    rng = torch.Generator(device=network.device).manual_seed(seed)
    limit = min(max_new_tokens, network.context - len(ids))
    termination = "context" if limit < max_new_tokens else "budget"
    with torch.inference_mode():
        network.reset()
        for token in ids:
            logits = network.step(token)
        for _ in range(limit):
            allowed = tokenizer.allowed_structure_ids(ids)
            probabilities = torch.softmax(logits[allowed] / temperature, dim=-1)
            token = allowed[int(torch.multinomial(probabilities, 1, generator=rng))]
            ids.append(token)
            if token == 2:
                termination = "eos"
                break
            logits = network.step(token)
    return ids, termination


def decode_sample(ids, termination):
    from solfege.notation.events import ABCEventTokenizer
    end = len(ids) - 1 if termination == "eos" else max(i for i, token in enumerate(ids) if token == 3) + 1
    text = ABCEventTokenizer().decode(ids[:end] + [2], check_kinds=False)
    return text, 0 if termination == "eos" else len(ids) - end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/joint500.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tonic", default="C")
    parser.add_argument("--mode", default="major")
    parser.add_argument("--pitch", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--rhythm", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--bars", type=int, default=8)
    parser.add_argument("--meter", default="4/4")
    parser.add_argument("--bpm", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=850)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--max-pitch-peak", type=int, choices=range(1, 6),
                        help="Optional post-generation pitch skill ceiling")
    parser.add_argument("--max-rhythm-peak", type=int, choices=range(1, 6),
                        help="Optional post-generation rhythm skill ceiling")
    args = parser.parse_args()
    if args.temperature <= 0 or args.max_new_tokens < 1:
        parser.error("temperature and max-new-tokens must be positive")

    from solfege.generation.conditions import FACT_MODES
    from solfege.generation.recurrent import RecurrentRWKV
    from solfege.training.io import write
    from evaluate import assess
    from solfege.rules.score import STANDARD

    fact = args.mode in FACT_MODES
    conditions = dict(v=2, task="scale_last_pitch" if fact else "declared",
                      key_evidence="scale_compatibility" if fact else "declared",
                      P=args.pitch, R=args.rhythm, tonic=args.tonic, mode=args.mode,
                      scale=True, B=args.bars, M=args.meter, Q=f"1/4={args.bpm}")
    if fact:
        conditions["ending_pitch"] = args.tonic
    network = RecurrentRWKV(args.checkpoint, device=args.device)
    ids, termination = sample(network, request_prompt(conditions), seed=args.seed,
                              temperature=args.temperature, max_new_tokens=args.max_new_tokens)
    text, unfinished = decode_sample(ids, termination)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    write(args.out.with_suffix(".json"), dict(checkpoint=str(args.checkpoint), conditions=conditions,
          seed=args.seed, temperature=args.temperature, termination=termination,
          unfinished_event_tokens=unfinished, token_ids=ids, standard=STANDARD,
          peak_limits=dict(P=args.max_pitch_peak, R=args.max_rhythm_peak),
          checks=assess(text, termination, conditions, max_pitch_peak=args.max_pitch_peak,
                        max_rhythm_peak=args.max_rhythm_peak)))
    print(f"{args.out} ({termination})")


if __name__ == "__main__":
    main()

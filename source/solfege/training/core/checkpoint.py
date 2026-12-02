"""Save one complete checkpoint and link last/best to it."""

from pathlib import Path
import torch

FORMAT = "rwkv-abc-checkpoint-v1"


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["format"] != FORMAT:
        raise ValueError("expected an RWKV ABC checkpoint")
    return state


def link_checkpoint(out, name, target):
    path = Path(out) / name
    temporary = path.with_suffix(".link")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(Path(target).name)
    temporary.replace(path)


def save_checkpoint(out, state, *, best=False):
    out = Path(out)
    target = out / f"update-{state['progress']['update']:06d}.pt"
    temporary = target.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(target)
    link_checkpoint(out, "last.pt", target)
    if best:
        link_checkpoint(out, "best.pt", target)
    return target

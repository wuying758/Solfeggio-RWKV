"""Shared, explicit training contracts (independent of producer packages)."""

from dataclasses import dataclass
from typing import Literal, Any
import math

RunMode = Literal["smoke", "probe", "train"]


def positive_int(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"{name}: integer {('>=0' if zero else '>0')} required")


@dataclass(frozen=True)
class X070Config:
    vocab_size: int = 295
    layers: int = 12
    width: int = 512
    head_size: int = 64
    context: int = 1024
    activation_checkpointing: bool = True

    def __post_init__(self):
        for k in ("vocab_size", "layers", "width", "head_size", "context"):
            positive_int(getattr(self, k), k)
        if (
            self.layers < 2
            or self.head_size != 64
            or self.width % 64
            or self.context % 16
            or (self.context > 1024)
        ):
            raise ValueError("x070 requires layers>=2, head64, width%64=0, context%16=0 and <=1024")
        if type(self.activation_checkpointing) is not bool:
            raise ValueError("boolean checkpointing required")


@dataclass(frozen=True)
class TrainConfig:
    model: X070Config
    mode: RunMode
    micro_batch: int
    accumulation: int
    max_updates: int | None
    warmup_updates: int
    lr_init: float
    lr_final: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    clip: float
    logit_penalty_weight: float
    seed: int
    eval_every: int
    checkpoint_every: int
    workers: int = 0


def validate_config(config: TrainConfig) -> None:
    if not isinstance(config.model, X070Config) or config.model.vocab_size != 295:
        raise ValueError("ABC training requires vocab295")
    if config.mode not in ("smoke", "probe", "train"):
        raise ValueError("unknown mode")
    for key in ("micro_batch", "accumulation", "max_updates", "eval_every", "checkpoint_every"):
        positive_int(getattr(config, key), key)
    for key in ("seed", "warmup_updates", "workers"):
        positive_int(getattr(config, key), key, zero=True)
    if config.workers != 0:
        raise ValueError("workers must be zero for committed sampling state")
    if config.warmup_updates >= config.max_updates:
        raise ValueError("warmup must be shorter than budget")
    for key in ("lr_init", "lr_final", "eps", "weight_decay", "clip", "logit_penalty_weight"):
        v = getattr(config, key)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f"invalid {key}")
    if (
        min(config.lr_init, config.lr_final, config.eps, config.clip) <= 0
        or config.lr_final > config.lr_init
    ):
        raise ValueError("invalid positive rates/clip")
    if len(config.betas) != 2 or any(
        (
            type(b) not in (int, float) or not math.isfinite(b) or (not 0 <= b < 1)
            for b in config.betas
        )
    ):
        raise ValueError("invalid betas")


def config_from_dict(value):
    value = dict(value)
    value["model"] = X070Config(**value["model"])
    value["betas"] = tuple(value["betas"])
    return TrainConfig(**value)




@dataclass(frozen=True)
class SegmentRef:
    segment_id: str
    sample_id: str
    group_id: str
    split: str
    relative_path: str
    byte_offset: int
    byte_length: int


@dataclass(frozen=True)
class TokenBatch:
    inputs: Any
    targets: Any
    mask: Any
    lengths: Any
    refs: tuple[SegmentRef, ...]


@dataclass(frozen=True)
class ObjectiveTerms:
    ce_sum: Any
    penalty_sum: Any
    valid_tokens: int


@dataclass
class TrainingProgress:
    update: int = 0
    supervised_tokens: int = 0
    input_tokens: int = 0
    compute_tokens: int = 0

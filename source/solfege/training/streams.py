"""Select the dataset for each training stage."""

from solfege.training.pretrain.stream import CorpusStream
from solfege.training.conditional.stream import ConditionStream
from solfege.training.joint_data.stream import JointStream
from solfege.training.tonal.stream import TonalStream

STAGES = ("pretrain", "conditional", "joint", "tonal")


def make_stream(stage, data, seed, *, corpus=None):
    if stage == "pretrain":
        from pathlib import Path
        from solfege.training.io import read
        from solfege.training.pretrain.continuation import FORMAT, ContinuationStream
        if read(Path(data) / "manifest.json")["format"] == FORMAT:
            return ContinuationStream(data, seed)
    if stage == "conditional":
        return ConditionStream(data, corpus, seed)
    return {"pretrain": CorpusStream, "joint": JointStream, "tonal": TonalStream}[stage](data, seed)

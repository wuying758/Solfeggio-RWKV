"""Build the bundled RWKV-7 CUDA model."""

import os
from pathlib import Path
from types import SimpleNamespace
import torch


def build_model(config, *, seed, build_dir, initialize=True):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.update(
        RWKV_MY_TESTING="x070", RWKV_KERNEL="", RWKV_JIT_ON="0",
        RWKV_HEAD_SIZE="64", RWKV_HEAD_L2WRAP_CE_CHUNK="0", RWKV_FLOAT_MODE="bf16",
        RWKV_ABC_BUILD_DIR=str(Path(build_dir).resolve()),
    )
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ".".join(map(str, torch.cuda.get_device_capability())))
    os.environ.setdefault("MAX_JOBS", "2")
    from solfege.backends.x070.model import RWKV

    args = SimpleNamespace(
        vocab_size=config.vocab_size, n_layer=config.layers, n_embd=config.width,
        dim_att=config.width, head_size=config.head_size, ctx_len=config.context,
        my_testing="x070", grad_cp=int(config.activation_checkpointing), accelerator="GPU",
    )
    model = RWKV(args)
    if initialize:
        model.load_state_dict(model.generate_init_weight())
    return model.cuda()

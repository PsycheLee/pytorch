import torch
from . import default_hooks as default

LOW_PRECISION_HOOKS = [
    default.fp16_compress_hook,
    default.bf16_compress_hook,
]


def apply_algorithms_comm_hooks_init():
    torch.distributed.algorithms._comm_hooks.default = default
    torch.distributed.algorithms._comm_hooks.LOW_PRECISION_HOOKS = LOW_PRECISION_HOOKS
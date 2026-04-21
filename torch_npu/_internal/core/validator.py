import torch
from torch_npu._internal._init_state import get_init_state

__all__ = [
    "validate_pre_extension_state",
    "validate_post_extension_state",
    "validate_distributed_ready",
]


def validate_pre_extension_state():
    import torch_npu

    state = get_init_state()

    if not hasattr(torch, "ops"):
        raise RuntimeError("torch.ops is not available before torch_npu extension init")

    if not hasattr(torch_npu, "_C"):
        raise RuntimeError("torch_npu._C is not available before extension init")

    if not state.privateuse1_backend_registered:
        raise RuntimeError("privateuse1 backend must be registered before torch_npu._C._initExtension()")

    if not state.dynamo_backends_registered:
        raise RuntimeError("dynamo backends must be registered before torch_npu._C._initExtension()")

    if not state.dynamo_device_interface_registered:
        raise RuntimeError("dynamo device interface must be registered before torch_npu._C._initExtension()")


def validate_post_extension_state():
    import torch_npu

    state = get_init_state()

    if not hasattr(torch_npu._C, "_initExtension"):
        raise RuntimeError("torch_npu._C._initExtension is not available")

    if not state.extension_initialized:
        raise RuntimeError("torch_npu._C._initExtension() must be completed before post-extension steps")


def validate_distributed_ready():
    state = get_init_state()

    if not state.extension_initialized:
        raise RuntimeError("distributed backend registration requires torch_npu._C._initExtension() first")

    if not state.distributed_backend_registered:
        raise RuntimeError("distributed backend has not been registered")

    if not state.distributed_initialized:
        raise RuntimeError("torch_npu.distributed has not been initialized")

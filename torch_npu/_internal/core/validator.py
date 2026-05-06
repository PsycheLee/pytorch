import torch
import torch_npu
from torch_npu._internal.core.state import _STATE


__all__ = [
    "validate_c_extension_children_ready",
    "validate_npu_extension_state",
    "validate_c_extension_state",
    "validate_distributed_state",
]


def validate_c_extension_children_ready(required_children):
    missing = [name for name in required_children if not hasattr(torch_npu._C, name)]
    if missing:
        raise RuntimeError(
            f"Required torch_npu._C child submodules are missing before Python import: {missing}"
        )


def validate_npu_extension_state():
    if not hasattr(torch, "ops"):
        raise RuntimeError("torch.ops is not available before torch_npu extension init")

    if not hasattr(torch_npu, "_C"):
        raise RuntimeError("torch_npu._C is not available before extension init")

    if not _STATE.privateuse1_backend_registered:
        raise RuntimeError(
            "privateuse1 backend must be registered before torch_npu._C._initExtension()"
        )

    if not _STATE.dynamo_backends_registered:
        raise RuntimeError(
            "dynamo backends must be registered before torch_npu._C._initExtension()"
        )

    if not _STATE.dynamo_device_interface_registered:
        raise RuntimeError(
            "dynamo device interface must be registered before torch_npu._C._initExtension()"
        )


def validate_c_extension_state():
    if not hasattr(torch_npu._C, "_initExtension"):
        raise RuntimeError("torch_npu._C._initExtension is not available")

    if not _STATE.extension_initialized:
        raise RuntimeError(
            "torch_npu._C._initExtension() must be completed before post-extension steps"
        )


def validate_distributed_state():
    if not _STATE.distributed_backend_registered:
        raise RuntimeError("distributed backend has not been registered")

    if not _STATE.distributed_initialized:
        raise RuntimeError("torch_npu.distributed has not been initialized")

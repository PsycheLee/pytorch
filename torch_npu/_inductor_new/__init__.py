"""
New NPU Inductor Backend - Clean extension of PyTorch GPU Triton backend.

Usage:
    TORCHINDUCTOR_NPU_BACKEND=new python train.py
"""

import torch

from torch._inductor.codegen.common import (
    register_backend_for_device,
    register_device_op_overrides,
)
from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
from torch._inductor.graph import GraphLowering

from .codegen.scheduling import NPUScheduling
from .codegen.wrapper import NPUWrapperCodegen
from .device_op_overrides import NPUDeviceOpOverrides
from .utils import (
    patch_is_gpu,
    patch_has_triton,
    patch_has_triton_package,
    patch_tuning_process,
    patch_tuning_process_pool,
    patch_triton_key,
    patch_debug_output_code,
    get_backend_name,
)


# Pre-load standard device op overrides (cpu, cuda, xpu, mps) before registering NPU.
# Without this, device_op_overrides_dict becomes non-empty after our registration,
# causing get_device_op_overrides() to skip its lazy import of CPU/CUDA/XPU overrides,
# which leads to KeyError when fallback code paths request those devices.
from torch._inductor.codegen.common import device_op_overrides_dict as _doo_dict
if not _doo_dict:
    from torch._inductor.codegen import cpu_device_op_overrides, mps_device_op_overrides  # noqa: F401
    from torch._inductor.codegen.cuda import device_op_overrides as _cuda_doo  # noqa: F401
    from torch._inductor.codegen.xpu import device_op_overrides as _xpu_doo  # noqa: F401

# Register device op overrides for NPU
register_device_op_overrides("npu", NPUDeviceOpOverrides())


def _patch_codegen_with_cpp_wrapper():
    """
    Patch GraphLowering.codegen_with_cpp_wrapper to support NPU.

    This is needed because the default implementation only handles cuda and xpu.
    """
    original_codegen_with_cpp_wrapper = GraphLowering.codegen_with_cpp_wrapper

    def npu_codegen_with_cpp_wrapper(self):
        # Add "npu" support to the device check
        if any(device in self.device_types for device in ["cuda", "xpu", "npu"]):
            return original_codegen_with_cpp_wrapper(self)
        else:
            # cpu
            return self.codegen()

    GraphLowering.codegen_with_cpp_wrapper = npu_codegen_with_cpp_wrapper


def register_backend():
    """
    Register the new NPU backend.

    This function is called by the old backend __init__.py
    when TORCHINDUCTOR_NPU_BACKEND=new is set.
    """
    # Apply utility patches first (device recognition and autotuning)
    patch_is_gpu()
    patch_has_triton()
    patch_tuning_process()
    patch_tuning_process_pool()
    patch_triton_key()
    patch_debug_output_code()

    # Patch GraphLowering to support NPU
    _patch_codegen_with_cpp_wrapper()

    # Register backend for NPU device using PyTorch GPU backend components
    register_backend_for_device(
        "npu",
        NPUScheduling,
        NPUWrapperCodegen,
        CppWrapperCpu,
    )

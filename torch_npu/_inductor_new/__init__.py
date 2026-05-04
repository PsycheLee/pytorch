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
from torch._inductor import config
from .codegen.cpp_wrapper import CppWrapperNpu
from torch._inductor.decomposition import register_decomposition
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

aten = torch.ops.aten


# Pre-load standard device op overrides (cpu, cuda, xpu, mps) before registering NPU.
# Without this, get_device_op_overrides() skips its lazy import of CPU/CUDA/XPU overrides
# because the dict is already non-empty (old backend may have registered 'npu').
# Check each device individually since the dict might already contain 'npu'.
from torch._inductor.codegen.common import device_op_overrides_dict as _doo_dict
if 'cpu' not in _doo_dict:
    from torch._inductor.codegen import cpu_device_op_overrides  # noqa: F401
if 'mps' not in _doo_dict:
    from torch._inductor.codegen import mps_device_op_overrides  # noqa: F401
if 'cuda' not in _doo_dict:
    from torch._inductor.codegen.cuda import device_op_overrides as _cuda_doo  # noqa: F401
if 'xpu' not in _doo_dict:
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


def _register_npu_decompositions():
    """Register NPU-specific decompositions."""
    @register_decomposition([aten.erfc])
    def erfc(x):
        return torch.ones_like(x) - torch.erf(x)


def _register_npu_fallbacks():
    """Register fallbacks for ops that NPU MLIR cannot handle."""
    from torch._inductor.lowering import make_fallback

    # Bessel functions not in CANN libdevice (j0, j1, y0, y1)
    fallback_ops = [
        aten.special_bessel_j0,
        aten.special_bessel_j1,
        aten.special_bessel_y0,
        aten.special_bessel_y1,
    ]
    for op in fallback_ops:
        make_fallback(op, warn=False)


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

    # Register NPU-specific decompositions and fallbacks
    _register_npu_decompositions()
    _register_npu_fallbacks()

    # Disable persistent reductions for NPU — Grid1D launch hangs on NPU driver.
    # GPU backend uses Grid1D which works for persistent reductions.
    # NPU needs GridNpu (not yet implemented) for persistent reductions.
    config.triton.persistent_reductions = False

    # Use CppWrapperNpu instead of CppWrapperCpu for AOTI support.
    # CppWrapperCpu is designed for CPU C++ kernels only and doesn't support
    # NPU Triton kernels (no cubin loading, no stream management).
    # CppWrapperNpu extends CppWrapperGpu with device="npu" for proper
    # Triton kernel support.
    register_backend_for_device(
        "npu",
        NPUScheduling,
        NPUWrapperCodegen,
        CppWrapperNpu,
    )

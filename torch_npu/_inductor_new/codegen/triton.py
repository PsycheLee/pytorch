"""NPU-specific Triton kernel codegen."""

import torch

from torch._inductor.codegen.triton import (
    TritonKernel,
    TritonKernelOverrides,
)
from torch._inductor.virtualized import V


class NPUTritonKernelOverrides(TritonKernelOverrides):
    """Map element-wise ops to CANN tl_math/libdevice instead of CUDA stubs."""

    @staticmethod
    def exp(x):
        return f"tl_math.exp({x})"

    @staticmethod
    def sqrt(x):
        return f"tl_math.sqrt({x})"

    @staticmethod
    def tanh(x):
        return f"tl_math.tanh({x})"

    @staticmethod
    def rsqrt(x):
        return f"tl.rsqrt({x})"

    @staticmethod
    def floor(x):
        return f"tl_math.floor({x})"

    @staticmethod
    def ceil(x):
        return f"tl_math.ceil({x})"

    @staticmethod
    def erf(x):
        return f"tl_math.erf({x})"

    @staticmethod
    def frexp(x):
        # Base calls triton_helpers.frexp(x) which uses PyTorch's libdevice → CUDA stubs.
        # Use CANN libdevice directly (import replaced by codegen_kernel override).
        cache_key = f"frexp({x})"
        if cse_val := V.kernel.cse.try_get(cache_key):
            return cse_val

        mantissa = V.kernel.cse.newvar(dtype=x.dtype)
        exponent = V.kernel.cse.newvar(dtype=torch.int32)
        y = V.kernel.cse.generate(
            V.kernel.compute,
            f"libdevice.ilogb({x}) + 1",
            dtype=torch.int32,
        )
        V.kernel.compute.writeline(
            f"{mantissa} = tl.where({x} == 0, 0, libdevice.ldexp({x}, -{y}))"
        )
        V.kernel.compute.writeline(
            f"{exponent} = tl.where({x} == 0, 0, {y})"
        )
        V.kernel.cse.put(cache_key, (mantissa, exponent))
        return (mantissa, exponent)

    @staticmethod
    def erfcx(x):
        # CANN libdevice is missing erfcx. Use the identity: erfcx(x) = (1 - erf(x)) * exp(x*x)
        # GPU backend emits libdevice.erfcx(x) which fails on NPU.
        return f"(1.0 - tl_math.erf({x})) * tl_math.exp({x} * {x})"

    @staticmethod
    def i1(x):
        # CANN libdevice is missing cyl_bessel_i1 (only has cyl_bessel_i0).
        # Use a Taylor series approximation for small x: I1(x) = x/2 + x^3/16 + x^5/384 + ...
        # For larger x, use the asymptotic relation: I1(x) ≈ exp(x)/sqrt(2*pi*x)
        # GPU backend emits libdevice.cyl_bessel_i1(x) which fails on NPU.
        return f"triton_helpers.bessel_i1({x})"

    @staticmethod
    def modified_bessel_i1(x):
        # Same as i1 — CANN libdevice is missing cyl_bessel_i1.
        # GPU backend emits libdevice.cyl_bessel_i1(x) which fails on NPU.
        return f"triton_helpers.bessel_i1({x})"

    @staticmethod
    def log_ndtr(x):
        # CANN libdevice is missing log_ndtr, and PyTorch's Triton override has no triton implementation.
        # GPU backend falls back to C++ (calc_log_ndtr). Use a numerical approximation:
        # log_ndtr(x) ≈ log(0.5 * (1 + erf(x / sqrt(2))))
        # For large negative x, use: log_ndtr(x) ≈ -x^2/2 - log(-x*sqrt(2*pi))
        return f"triton_helpers.log_ndtr({x})"

    @staticmethod
    def round(x):
        # CANN libdevice.nearbyint only supports fp32, not fp64.
        # GPU backend emits libdevice.nearbyint(x) which fails for fp64 on NPU.
        # Use tl.math.round() which has a software fallback for all dtypes.
        return f"tl_math.round({x})"

    @staticmethod
    def minimum(a, b):
        # NPU requires explicit PropagateNan.ALL for correct NaN propagation.
        # Base class emits triton_helpers.minimum(a, b) without the parameter.
        return f"triton_helpers.minimum({a}, {b}, tl.PropagateNan.ALL)"

    @staticmethod
    def maximum(a, b):
        # NPU requires explicit PropagateNan.ALL for correct NaN propagation.
        # Base class emits triton_helpers.maximum(a, b) without the parameter.
        return f"triton_helpers.maximum({a}, {b}, tl.PropagateNan.ALL)"


class NPUTritonKernel(TritonKernel):
    """
    NPU-specific Triton kernel.

    Extends TritonKernel for NPU-specific behavior:
    - Memory alignment (32-byte for NPU)
    - NPU-specific kernel launch configuration
    - CANN libdevice import replacement
    """

    overrides = NPUTritonKernelOverrides

    def get_aligned_numel(self, dtype):
        """
        NPU requires 32-byte alignment for memory access.

        Args:
            dtype: PyTorch dtype

        Returns:
            Number of elements to align to 32 bytes
        """
        byte_per_numel = {
            torch.float32: 4,
            torch.float64: 8,
            torch.float16: 2,
            torch.bfloat16: 2,
            torch.int32: 4,
            torch.int64: 8,
            torch.int16: 2,
            torch.int8: 1,
            torch.bool: 1,
        }
        bytes_per_elem = byte_per_numel.get(dtype, 4)
        return 32 // bytes_per_elem

    def codegen_kernel(self, name=None):
        src_code = super().codegen_kernel(name)
        if name is None:
            src_code = src_code.replace(
                "from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math",
                "from torch_npu._inductor_new.runtime.triton_helpers import libdevice, math as tl_math",
            )
        return src_code

"""NPU Triton runtime helpers — CANN libdevice wiring.

Provides the correct libdevice and math for NPU, replacing PyTorch's default
CUDA stubs with CANN implementations.
"""

import math as _math

import triton
import triton.language as tl

try:
    extension = tl.extra.cann.extension
    libdevice = tl.extra.cann.libdevice
except Exception:
    libdevice = tl.extra.ascend.libdevice

math = tl.math
tl_math = tl.math


@triton.jit
def exp(x, use_fast_math: tl.constexpr):
    _LOG_2_E = tl.constexpr(_math.log2(_math.e))
    return tl_math.exp(x * _LOG_2_E)


@triton.jit
def frexp(x):
    y = libdevice.ilogb(x) + 1
    exponent = tl.where(x == 0, 0, y)
    mantissa = tl.where(x == 0, 0, libdevice.ldexp(x, -y))
    return mantissa, exponent


@triton.jit
def erfc(x):
    return 1.0 - tl_math.erf(x)


@triton.jit
def minimum(a, b, propagate_nan: tl.constexpr):
    # NPU requires explicit PropagateNan parameter for correct NaN behavior.
    # GPU backend uses a != a NaN detection which doesn't work on NPU.
    return tl.minimum(a, b, propagate_nan)


@triton.jit
def maximum(a, b, propagate_nan: tl.constexpr):
    # NPU requires explicit PropagateNan parameter for correct NaN behavior.
    # GPU backend uses a != a NaN detection which doesn't work on NPU.
    return tl.maximum(a, b, propagate_nan)


# Provide set_driver_to_gpu / set_driver_to_cpu as no-ops
# (CANN backend is already active on NPU)
def set_driver_to_gpu():
    pass


def set_driver_to_cpu():
    pass

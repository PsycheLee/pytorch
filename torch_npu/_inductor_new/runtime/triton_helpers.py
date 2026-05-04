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
def bessel_i1(x):
    # Modified Bessel function of the first kind, order 1.
    # CANN libdevice is missing cyl_bessel_i1.
    # Approximation using Taylor series for |x| < 3, asymptotic for |x| >= 3.
    ax = tl.abs(x)
    result = tl.where(
        ax < 3.0,
        _bessel_i1_taylor(x),
        _bessel_i1_asymptotic(x),
    )
    return result


@triton.jit
def _bessel_i1_taylor(x):
    # Taylor series expansion: I1(x) = x/2 + x^3/16 + x^5/384 + x^7/18432 + ...
    x2 = x * x
    result = x / 2.0
    term = x / 2.0
    for k in range(1, 8):
        term = term * x2 / (4.0 * k * (k + 1))
        result = result + term
    return result


@triton.jit
def _bessel_i1_asymptotic(x):
    # Asymptotic expansion: I1(x) ≈ exp(x) / sqrt(2*pi*x) * (1 - 3/(8x) + 15/(128x^2))
    ax = tl.abs(x)
    pi = tl.constexpr(3.141592653589793)
    result = tl_math.exp(ax) / tl_math.sqrt(2.0 * pi * ax) * (1.0 - 3.0 / (8.0 * ax) + 15.0 / (128.0 * ax * ax))
    return tl.where(x > 0, result, -result)


@triton.jit
def log_ndtr(x):
    # log of the normal CDF (standard normal distribution).
    # CANN libdevice is missing log_ndtr, and PyTorch has no Triton implementation.
    # Approximation: log_ndtr(x) ≈ log(0.5 * (1 + erf(x / sqrt(2))))
    # For large negative x, use asymptotic: log_ndtr(x) ≈ -x^2/2 - log(-x*sqrt(2*pi))
    sqrt2 = tl.constexpr(1.4142135623730951)
    pi = tl.constexpr(3.141592653589793)
    result = tl.where(
        x >= 0.0,
        tl_math.log(0.5 * (1.0 + tl_math.erf(x / sqrt2))),
        -0.5 * x * x - tl_math.log(-x * tl_math.sqrt(2.0 * pi)),
    )
    return result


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

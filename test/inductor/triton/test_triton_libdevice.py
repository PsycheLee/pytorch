"""
Triton kernel tests for missing libdevice functions (Category 2 + new backend libdevice failures).

Tests: pointwise_erfcx, pointwise_i1, pointwise_log_ndtr, pointwise_modified_bessel_i1,
       round_correctness, exp2, isinf, tan, remainder, round, expm1, log2, log1p, angle, div

Why the old backend passes: These ops are in the FALLBACK_LIST, so they dispatch
to AclNN instead of being fused into Triton kernels.

Why the new backend fails: The new backend tries to fuse these ops into Triton
kernels, emitting libdevice calls that don't exist in CANN or crash BiShengIR:
- erfcx, cyl_bessel_i1, atan2, signbit — not in CANN libdevice
- nearbyint — only accepts fp32, not fp64
- exp2, tan, expm1, log2, log1p, isinf, isnan, trunc — missing or broken

All tests launch verbatim Triton kernels from the new backend output_code.py.
"""

import pytest
import torch
import triton
import triton.language as tl
import triton.compiler.errors as tce
from triton.compiler.errors import MLIRCompilationError

from torch_npu._inductor_new.runtime.triton_helpers import (
    libdevice, math as tl_math,
)


# ---------------------------------------------------------------------------
# Kernels from original Category 2 (old backend fallback)
# ---------------------------------------------------------------------------

@triton.jit
def triton_poi_fused_special_erfcx_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_pointwise_erfcx_npu."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.erfcx(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_special_i1_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_pointwise_i1_npu."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.cyl_bessel_i1(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_special_modified_bessel_i1_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_pointwise_modified_bessel_i1_npu."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.cyl_bessel_i1(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_log_ndtr_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_pointwise_log_ndtr_npu."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.erfcx(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_round_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_round_correctness_npu."""
    xnumel = 200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.nearbyint(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


# ---------------------------------------------------------------------------
# Additional kernels from new backend libdevice failures
# ---------------------------------------------------------------------------

@triton.jit
def triton_poi_fused_exp2_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """exp2 — from test_exp2_npu new backend."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.exp2(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_isinf_0(
    in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK: tl.constexpr,
):
    """isinf/isnan — from test_isinf_npu new backend."""
    xnumel = 5
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.isinf(tmp0).to(tl.int1)
    tmp2 = libdevice.isnan(tmp0).to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
    tl.store(out_ptr1 + (x0), tmp2, xmask)


@triton.jit
def triton_poi_fused_tan_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """tan — from test_tan_npu new backend."""
    xnumel = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.tan(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_remainder_0(
    in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """remainder with signbit — from test_remainder_npu new backend."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp2 = (tmp0 % tmp1)
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tmp2 != tmp3
    tmp5 = (libdevice.signbit(tmp2) != 0) if (tmp2).dtype is tl.float32 else tmp2 < 0
    tmp6 = (libdevice.signbit(tmp1) != 0) if (tmp1).dtype is tl.float32 else tmp1 < 0
    tmp7 = tmp5 != tmp6
    tmp8 = tmp4 & tmp7
    tmp9 = tmp2 + tmp1
    tmp10 = tl.where(tmp8, tmp9, tmp2)
    tl.store(out_ptr0 + (x0), tmp10, xmask)


@triton.jit
def triton_poi_fused_round_new_0(
    in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK: tl.constexpr,
):
    """nearbyint fp32 — from test_round_npu new backend."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.nearbyint(tmp0)
    tmp2 = 100.0
    tmp3 = tmp0 * tmp2
    tmp4 = libdevice.nearbyint(tmp3)
    tmp5 = 0.01
    tmp6 = tmp4 * tmp5
    tl.store(out_ptr0 + (x0), tmp1, xmask)
    tl.store(out_ptr1 + (x0), tmp6, xmask)


@triton.jit
def triton_poi_fused_expm1_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """expm1 — from test_expm1_npu new backend."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = libdevice.expm1(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_log2_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """log2 — from test_log2_npu new backend."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = libdevice.log2(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_log1p_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """log1p — from test_log1p_npu new backend."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = libdevice.log1p(tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def triton_poi_fused_angle_0(
    in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """atan2 for complex angle — from test_angle_npu new backend."""
    xnumel = 9
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = libdevice.isnan(tmp0).to(tl.int1)
    tmp4 = libdevice.atan2(tmp2, tmp3)
    tmp5 = float("nan")
    tmp6 = tl.where(tmp1, tmp5, tmp4)
    tl.store(out_ptr0 + (x0), tmp6, xmask)


@triton.jit
def triton_poi_fused_div_floor_divide_0(
    in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4,
    xnumel, XBLOCK: tl.constexpr,
):
    """div/floor_divide with trunc — from test_div1_npu new backend."""
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp2 = (tmp0 / tmp1)
    tmp3 = tl_math.floor(tmp2)
    tmp4 = libdevice.trunc(tmp2)
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tl.store(out_ptr1 + (x0), tmp3, xmask)
    tl.store(out_ptr2 + (x0), tmp4, xmask)
    tl.store(out_ptr3 + (x0), tmp2, xmask)
    tl.store(out_ptr4 + (x0), tmp3, xmask)


# ---------------------------------------------------------------------------
# All 15 tests xfail — these reproduce libdevice failures
# ---------------------------------------------------------------------------

@pytest.mark.xfail(
    reason="libdevice.erfcx not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_erfcx_kernel(device):
    """erfcx — not in CANN libdevice."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_special_erfcx_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.cyl_bessel_i1 not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_i1_kernel(device):
    """cyl_bessel_i1 — not in CANN libdevice."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_special_i1_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.cyl_bessel_i1 not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_modified_bessel_i1_kernel(device):
    """modified_bessel_i1 — not in CANN libdevice."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_special_modified_bessel_i1_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.erfcx not available in CANN libdevice (used by log_ndtr)",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_log_ndtr_kernel(device):
    """log_ndtr — erfcx not in CANN libdevice."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_log_ndtr_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.nearbyint only supports fp32 in CANN, kernel uses fp64",
    raises=(AttributeError, RuntimeError, ValueError, tce.CompilationError),
)
def test_round_correctness_kernel(device):
    """round fp64 — nearbyint doesn't support fp64 in CANN."""
    x = torch.arange(-10, 10, 0.1, device=device, dtype=torch.float64)
    out = torch.empty(200, device=device, dtype=torch.float64)
    grid = (1,)
    triton_poi_fused_round_0[grid](x, out, 200, 200)


@pytest.mark.xfail(
    reason="libdevice.exp2 not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_exp2_kernel(device):
    """exp2 — from test_exp2_npu new backend."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_exp2_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.isinf/isnan not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_isinf_kernel(device):
    """isinf/isnan — from test_isinf_npu new backend."""
    x = torch.randn(5, device=device, dtype=torch.float32)
    out0 = torch.empty(5, device=device, dtype=torch.bool)
    out1 = torch.empty(5, device=device, dtype=torch.bool)
    grid = (1,)
    triton_poi_fused_isinf_0[grid](x, out0, out1, 5, 5)


@pytest.mark.xfail(
    reason="libdevice.tan not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_tan_kernel(device):
    """tan — from test_tan_npu new backend."""
    x = torch.randn(256, device=device, dtype=torch.float32)
    out = torch.empty(256, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_tan_0[grid](x, out, 256, 256)


@pytest.mark.xfail(
    reason="libdevice.signbit not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_remainder_kernel(device):
    """remainder with signbit — from test_remainder_npu new backend."""
    a = torch.randn(64, device=device, dtype=torch.float32)
    b = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_remainder_0[grid](a, b, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.nearbyint only supports fp32 in CANN",
    raises=(AttributeError, RuntimeError, ValueError, tce.CompilationError),
)
def test_round_kernel(device):
    """round fp32 — from test_round_npu new backend."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out0 = torch.empty(64, device=device, dtype=torch.float32)
    out1 = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_round_new_0[grid](x, out0, out1, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.expm1 not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_expm1_kernel(device):
    """expm1 — from test_expm1_npu new backend."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_expm1_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.log2 not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_log2_kernel(device):
    """log2 — from test_log2_npu new backend."""
    x = torch.abs(torch.randn(64, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_log2_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.log1p not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_log1p_kernel(device):
    """log1p — from test_log1p_npu new backend."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_log1p_0[grid](x, out, 64, 64)


@pytest.mark.xfail(
    reason="libdevice.atan2 not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_angle_kernel(device):
    """atan2 for complex angle — from test_angle_npu new backend."""
    a = torch.randn(9, device=device, dtype=torch.float32)
    b = torch.randn(9, device=device, dtype=torch.float32)
    c = torch.randn(9, device=device, dtype=torch.float32)
    out = torch.empty(9, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_angle_0[grid](a, b, c, out, 9, 9)


@pytest.mark.xfail(
    reason="libdevice.trunc not available in CANN libdevice",
    raises=(AttributeError, RuntimeError, MLIRCompilationError),
)
def test_div_kernel(device):
    """div/floor_divide with trunc — from test_div1_npu new backend."""
    a = torch.randn(64, device=device, dtype=torch.float32)
    b = torch.randn(64, device=device, dtype=torch.float32)
    out0 = torch.empty(64, device=device, dtype=torch.float32)
    out1 = torch.empty(64, device=device, dtype=torch.float32)
    out2 = torch.empty(64, device=device, dtype=torch.float32)
    out3 = torch.empty(64, device=device, dtype=torch.float32)
    out4 = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_div_floor_divide_0[grid](a, b, out0, out1, out2, out3, out4, 64, 64)

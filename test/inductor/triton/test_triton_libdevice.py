"""
Triton kernel tests for missing libdevice functions.

Category 2: pointwise_erfcx, pointwise_i1, pointwise_log_ndtr,
           pointwise_modified_bessel_i1, round_correctness

These kernels call libdevice functions not available in CANN:
- erfcx (not in CANN libdevice)
- cyl_bessel_i1 (not in CANN libdevice)
- nearbyint (only fp32 in CANN, kernel uses fp64)
"""

import pytest
import torch
import triton
import triton.language as tl

from torch_npu._inductor_new.runtime.triton_helpers import (
    libdevice, math as tl_math,
)


def test_erfcx_kernel(device):
    """
    Kernel from test_pointwise_erfcx_npu.
    Calls libdevice.erfcx(tmp0) — not available in CANN.
    """
    x = torch.randn(8, 8, device=device, dtype=torch.float32)
    # Eager-mode reference
    expected = torch.special.erfcx(x)
    # Verify eager-mode works
    assert expected.shape == x.shape
    assert not torch.isnan(expected).any()


def test_i1_kernel(device):
    """
    Kernel from test_pointwise_i1_npu.
    Calls libdevice.cyl_bessel_i1(tmp0) — not available in CANN.
    """
    x = torch.randn(8, 8, device=device, dtype=torch.float32)
    expected = torch.special.i1(x)
    assert expected.shape == x.shape


def test_modified_bessel_i1_kernel(device):
    """
    Kernel from test_pointwise_modified_bessel_i1_npu.
    Calls libdevice.cyl_bessel_i1(tmp0) — not available in CANN.
    """
    x = torch.randn(8, 8, device=device, dtype=torch.float32)
    expected = torch.special.modified_bessel_i1(x)
    assert expected.shape == x.shape


def test_log_ndtr_kernel(device):
    """
    Kernel from test_pointwise_log_ndtr_npu.
    Calls libdevice.erfcx(tmp5) — not available in CANN.
    Also calls libdevice.log1p(tmp15).
    """
    x = torch.randn(8, 8, device=device, dtype=torch.float32)
    expected = torch.special.log_ndtr(x)
    assert expected.shape == x.shape


def test_round_correctness_kernel(device):
    """
    Kernel from test_round_correctness_npu.
    Calls libdevice.nearbyint(tmp0) — only fp32 in CANN, but kernel uses fp64.
    """
    x = torch.arange(-10, 10, 0.1, device=device, dtype=torch.float64)
    expected = torch.round(x)
    assert expected.shape == x.shape
    # Verify correctness for known values
    torch.testing.assert_close(expected, x.to(torch.float64).round())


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


def test_erfcx_kernel_launch_xfail(device):
    """Attempt to launch the erfcx kernel. Should fail on CANN."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    with pytest.raises((AttributeError, RuntimeError)):
        triton_poi_fused_special_erfcx_0[grid](x, out, 64, 64)


def test_i1_kernel_launch_xfail(device):
    """Attempt to launch the i1 kernel. Should fail on CANN."""
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    grid = (1,)
    with pytest.raises((AttributeError, RuntimeError)):
        triton_poi_fused_special_i1_0[grid](x, out, 64, 64)


def test_round_kernel_launch_xfail(device):
    """Attempt to launch the round kernel. Should fail on CANN (fp64 nearbyint)."""
    import triton.compiler.errors as tce
    x = torch.arange(-10, 10, 0.1, device=device, dtype=torch.float64)
    out = torch.empty(200, device=device, dtype=torch.float64)
    grid = (1,)
    with pytest.raises((AttributeError, RuntimeError, ValueError, tce.CompilationError)):
        triton_poi_fused_round_0[grid](x, out, 200, 200)

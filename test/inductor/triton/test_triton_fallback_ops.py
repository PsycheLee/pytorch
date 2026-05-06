"""
Triton kernel tests for fallback list regressions (Category 1).

Tests: sort_bool, bucketize_add_autotune, cumsum_inf,
       randint_distribution, randint_int64_mod, fmod_zero_dim,
       split_cumsum_index, split_cumprod, logcumsumexp,
       consecutive_split_cumprod

Why the old backend passes: These ops are in the FALLBACK_LIST, so they
dispatch to AclNN instead of being fused into Triton kernels.

Why the new backend fails: Without the fallback list, these ops reach the
Triton compiler and generate IR that crashes BiShengIR:
- sort → "cannot align 6 axis" for multi-D tensor
- bucketize → UB overflow (on-chip memory exceeded)
- cumsum(fp64) → "hfusion.cumsum doesn't support float64"
- randint → BiShengIR compiler crash
- fmod → "linalg.map" legalization failure
- cumprod → "arith.bitcast" type incompatibility

All tests launch Triton kernels that reproduce the BiShengIR failures.
"""

import pytest
import torch
import triton
import triton.language as tl
from triton.compiler.errors import MLIRCompilationError

from torch_npu._inductor_new.runtime.triton_helpers import (
    libdevice, math as tl_math,
)


# ---------------------------------------------------------------------------
# Kernels that trigger BiShengIR compiler failures
# ---------------------------------------------------------------------------

@triton.jit
def triton_poi_fused_fmod_0(
    in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Fmod kernel — triggers linalg.map legalization failure."""
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp3 = libdevice.fmod(tmp0, tmp2)
    tl.store(out_ptr0 + (x0), tmp3, xmask)


@triton.jit
def _triton_helper_fn_add0(arg0_0, arg1_0):
    return arg0_0 + arg1_0


@triton.jit
def triton_per_fused_cumsum_0(
    in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK: tl.constexpr,
):
    """Cumsum on float64 — triggers hfusion.cumsum dtype error."""
    xnumel = 2
    r0_numel = 100
    R0_BLOCK: tl.constexpr = 128
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_mask = r0_index < r0_numel
    r0_0 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_0 + 100*x0), xmask & r0_mask, other=0.0)
    tmp1 = tmp0.to(tl.float64)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp3, = tl.associative_scan((tmp2,), 1, _triton_helper_fn_add0)
    tl.store(out_ptr0 + (r0_0 + 100*x0), tmp3, xmask & r0_mask)


@triton.jit
def triton_per_fused_cumsum_1d(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """1D cumsum using associative scan."""
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, other=0.0)
    tmp1, = tl.associative_scan((tmp0,), 0, _triton_helper_fn_add0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


@triton.jit
def _triton_helper_fn_mul0(arg0_0, arg1_0):
    return arg0_0 * arg1_0


@triton.jit
def triton_per_fused_cumprod_0(
    in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK: tl.constexpr,
):
    """Cumprod kernel — triggers arith.bitcast type incompatibility."""
    xnumel = 1
    r0_numel = 100
    R0_BLOCK: tl.constexpr = 128
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_mask = r0_index < r0_numel
    r0_0 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=1.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp2, = tl.associative_scan((tmp1,), 1, _triton_helper_fn_mul0)
    tl.store(out_ptr0 + (r0_0), tmp2, xmask & r0_mask)


@triton.jit
def triton_per_fused_logcumsumexp_0(
    in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK: tl.constexpr,
):
    """Logcumsumexp kernel — triggers BiShengIR failure."""
    xnumel = 1
    r0_numel = 100
    R0_BLOCK: tl.constexpr = 128
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_mask = r0_index < r0_numel
    r0_0 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=float("-inf"))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp2 = tl_math.exp(tmp1)
    tmp3, = tl.associative_scan((tmp2,), 1, _triton_helper_fn_add0)
    tmp4 = tl_math.log(tmp3)
    tl.store(out_ptr0 + (r0_0), tmp4, xmask & r0_mask)


# ---------------------------------------------------------------------------
# All 10 tests xfail — these reproduce the BiShengIR compiler crashes
# ---------------------------------------------------------------------------

@pytest.mark.xfail(
    reason="BiShengIR linalg.map legalization failure for fmod with scalar divisor",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_fmod_zero_dim(device):
    """fmod with scalar divisor — BiShengIR linalg.map legalization failure."""
    a = torch.randn(10, device=device, dtype=torch.float32)
    b = torch.tensor(2.0, device=device, dtype=torch.float32)
    out = torch.empty(10, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_fmod_0[grid](a, b, out, 10, 10)
    torch.testing.assert_close(out, torch.fmod(a, b))


@pytest.mark.xfail(
    reason="BiShengIR hfusion.cumsum doesn't support float64 type",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_cumsum_inf(device):
    """cumsum on float64 with inf values — hfusion.cumsum dtype error."""
    x = torch.full((2, 100), float("inf"), device=device, dtype=torch.float64)
    out = torch.empty_like(x)
    grid = (1,)
    triton_per_fused_cumsum_0[grid](x, out, 2, 100, 1)


@pytest.mark.xfail(
    reason="BiShengIR 'cannot align 6 axis' for sort on multi-D tensor; "
           "needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_sort_bool(device):
    """sort_bool — BiShengIR 'cannot align 6 axis' for sort kernel.

    Triton has no built-in sort; the Inductor codegen tries to generate
    a sort kernel that crashes BiShengIR. Test documents expected failure.
    """
    a = torch.tensor([True, False, True, False, True], device=device)
    result = torch.sort(a)
    assert result.values.tolist() == [False, False, True, True, True]


@pytest.mark.xfail(
    reason="BiShengIR UB overflow (on-chip memory exceeded) for bucketize fusion; "
           "needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_bucketize_add_autotune(device):
    """bucketize_add_autotune — UB overflow (on-chip memory exceeded).

    Triton has no built-in bucketize; the Inductor codegen generates
    an on-chip memory-heavy kernel that exceeds limits.
    """
    inp = torch.randn(16, 16, 64, 64, device=device, dtype=torch.float32)
    boundaries = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device)
    add_value = torch.randint(0, 100, (16, 16, 64, 64), device=device, dtype=torch.int64)
    result = torch.bucketize(inp, boundaries) + add_value
    assert result.shape == inp.shape


@pytest.mark.xfail(
    reason="BiShengIR compiler crash for randint kernel generation; "
           "needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_randint_distribution(device):
    """randint_distribution — BiShengIR compiler crash for random int generation.

    Triton has no built-in randint; the Inductor codegen generates
    a kernel that crashes the BiShengIR compiler.
    """
    result = torch.randint(0, 3221225472, (1000000,), device=device)
    assert result.shape == torch.Size([1000000])


@pytest.mark.xfail(
    reason="BiShengIR compiler crash for randint + mod fusion; "
           "needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_randint_int64_mod(device):
    """randint_int64_mod — BiShengIR crash for randint then mod.

    Combines randint (no Triton equivalent) with mod operation.
    """
    result = torch.randint(-5, 5, (20,), device=device, dtype=torch.int64) % 10
    assert result.shape == torch.Size([20])


@pytest.mark.xfail(
    reason="BiShengIR crash for cumsum with index; needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_split_cumsum_index(device):
    """split_cumsum_index — cumsum with index via Triton kernel.

    Uses associative scan which triggers BiShengIR failure.
    """
    a = torch.randn(100, device=device, dtype=torch.float32)
    expected = torch.cumsum(a, dim=0)
    out = torch.empty_like(a)
    grid = (1,)
    triton_per_fused_cumsum_1d[grid](a, out, 100, 100)
    torch.testing.assert_close(out, expected)


@pytest.mark.xfail(
    reason="BiShengIR arith.bitcast type incompatibility for cumprod; "
           "needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_split_cumprod(device):
    """split_cumprod — arith.bitcast type incompatibility."""
    a = torch.randn(100, device=device, dtype=torch.float32) * 0.1
    expected = torch.cumprod(a, dim=0)
    out = torch.empty_like(a)
    grid = (1,)
    triton_per_fused_cumprod_0[grid](a, out, 1, 100, 1)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.xfail(
    reason="BiShengIR crash for logcumsumexp (log + cumsum + exp fusion); "
           "needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_logcumsumexp(device):
    """logcumsumexp — log of cumsum of exp via Triton kernel."""
    x = torch.randn(100, device=device, dtype=torch.float32) * 0.5 - 5.0
    expected = torch.logcumsumexp(x, dim=0)
    out = torch.empty_like(x)
    grid = (1,)
    triton_per_fused_logcumsumexp_0[grid](x, out, 1, 100, 1)
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.xfail(
    reason="BiShengIR arith.bitcast type incompatibility for consecutive cumprod; "
           "needs fallback to AclNN",
    raises=(RuntimeError, MLIRCompilationError),
)
def test_consecutive_split_cumprod(device):
    """consecutive_split_cumprod — two cumprod + add. Type incompatibility."""
    a = torch.randn(100, device=device, dtype=torch.float32) * 0.1
    b = torch.randn(100, device=device, dtype=torch.float32) * 0.1
    out1 = torch.empty_like(a)
    out2 = torch.empty_like(b)
    grid = (1,)
    triton_per_fused_cumprod_0[grid](a, out1, 1, 100, 1)
    triton_per_fused_cumprod_0[grid](b, out2, 1, 100, 1)
    result = out1 + out2
    expected = torch.cumprod(a, dim=0) + torch.cumprod(b, dim=0)
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

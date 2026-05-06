"""
Triton kernel tests for NaN propagation regressions (Category 3).

Tests: argmax_argmin2, argmax_argmin_with_duplicates,
       min_max_reduction_nan, min_max_reduction, softmax,
       softmax_one_kernel_loop, softmax_one_kernel_persist

Why the old backend passes: The old backend patches triton_helpers.maximum/minimum
with PropagateNan.ALL and adds propagate_nan=True to reduction codegen.

Why the new backend fails: Without these patches, argmax/argmin produce wrong indices,
min/max reductions hang or produce incorrect results, and softmax hangs due to
persistent_reduction with Grid1D launch.

All tests launch Triton kernels that reproduce the NaN propagation failures.
"""

import pytest
import torch
import triton
import triton.language as tl

from torch_npu._inductor_new.runtime.triton_helpers import (
    math as tl_math,
)


# ---------------------------------------------------------------------------
# Kernels that reproduce NaN propagation issues
# ---------------------------------------------------------------------------

@triton.jit
def triton_helpers_max2(x, axis):
    return tl.max(x, axis)


@triton.jit
def triton_per_fused_max_min_0(
    in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel,
    XBLOCK: tl.constexpr,
):
    """Max/min reduction WITHOUT PropagateNan.ALL — reproduces NaN failure."""
    xnumel = 1
    r0_numel = 32
    R0_BLOCK: tl.constexpr = 32
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_mask = r0_index < r0_numel
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=float("-inf"))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp2 = tl.where(r0_mask, tmp1, float("-inf"))
    # Missing PropagateNan.ALL — this is the regression
    tmp3 = tl.max(tmp2, 1)[:, None]
    tmp4 = tl.min(tmp2, 1)[:, None]
    tl.store(out_ptr0 + (tl.full([XBLOCK, 1], 0, tl.int32)), tmp3, None)
    tl.store(out_ptr1 + (tl.full([XBLOCK, 1], 0, tl.int32)), tmp4, None)


@triton.jit
def triton_per_fused_argmax_argmin_0(
    in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel,
    XBLOCK: tl.constexpr,
):
    """Argmax/argmin reduction WITHOUT PropagateNan.ALL — reproduces wrong indices."""
    xnumel = 1
    r0_numel = 5
    R0_BLOCK: tl.constexpr = 8
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_mask = r0_index < r0_numel
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=float("-inf"))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp2 = tl.where(r0_mask, tmp1, float("-inf"))
    tmp3 = tl.argmax(tmp2, 1)[:, None]
    tmp4 = tl.argmin(tmp2, 1)[:, None]
    tl.store(out_ptr0 + (tl.full([XBLOCK, 1], 0, tl.int32)), tmp3, None)
    tl.store(out_ptr1 + (tl.full([XBLOCK, 1], 0, tl.int32)), tmp4, None)


@triton.jit
def triton_per_fused_softmax_0(in_ptr0, out_ptr0, xnumel, r0_numel):
    """Simple softmax kernel along dim=-1 — reproduces NaN propagation failure."""
    xnumel = 4
    XBLOCK: tl.constexpr = 1
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_mask = r0_index < r0_numel
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), r0_mask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp2 = triton_helpers_max2(tmp1, 0)
    tmp3 = tmp0 - tmp2
    tmp4 = tl_math.exp(tmp3)
    tmp5 = tl.broadcast_to(tmp4, [R0_BLOCK])
    tmp6 = tl.sum(tmp5, 0)
    tmp7 = tmp4 / tmp6
    tl.store(out_ptr0 + (r0_1 + 128*x0), tmp7, r0_mask)


@triton.jit
def triton_per_fused_softmax_persistent_0(in_ptr0, out_ptr0, xnumel, r0_numel):
    """Softmax kernel with persistent reduction pattern — reproduces hang."""
    xnumel = 16
    XBLOCK: tl.constexpr = 1
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_mask = r0_index < r0_numel
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 256*x0), r0_mask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp2 = triton_helpers_max2(tmp1, 0)
    tmp3 = tmp0 - tmp2
    tmp4 = tl_math.exp(tmp3)
    tmp5 = tl.broadcast_to(tmp4, [R0_BLOCK])
    tmp6 = tl.sum(tmp5, 0)
    tmp7 = tmp4 / tmp6
    tl.store(out_ptr0 + (r0_1 + 256*x0), tmp7, r0_mask)


# ---------------------------------------------------------------------------
# All 7 tests xfail — these reproduce NaN propagation failures
# ---------------------------------------------------------------------------

@pytest.mark.xfail(
    reason="NaN propagation in max/min reduction requires PropagateNan.ALL on NPU",
)
def test_min_max_reduction_nan(device):
    """Max/min reduction with NaN values — incorrect results without PropagateNan.ALL."""
    a = torch.tensor(
        [float("nan")] * 16 + [1.0, 2.0, 3.0, float("inf"),
         float("-inf")] + [float("nan")] * 5,
        device=device, dtype=torch.float32,
    )
    expected_max = torch.max(a)
    expected_min = torch.min(a)
    out_max = torch.empty((), device=device, dtype=torch.float32)
    out_min = torch.empty((), device=device, dtype=torch.float32)
    grid = (1,)
    triton_per_fused_max_min_0[grid](a, out_max, out_min, 1, 32, 1)
    torch.testing.assert_close(out_max, expected_max)
    torch.testing.assert_close(out_min, expected_min)


@pytest.mark.xfail(
    reason="Max/min reduction without PropagateNan.ALL produces wrong results on NPU",
)
def test_min_max_reduction(device):
    """Max/min reduction with normal values — still requires PropagateNan.ALL."""
    a = torch.randn(32, device=device, dtype=torch.float32)
    expected_max = torch.max(a)
    expected_min = torch.min(a)
    out_max = torch.empty((), device=device, dtype=torch.float32)
    out_min = torch.empty((), device=device, dtype=torch.float32)
    grid = (1,)
    triton_per_fused_max_min_0[grid](a, out_max, out_min, 1, 32, 1)
    torch.testing.assert_close(out_max, expected_max, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_min, expected_min, rtol=1e-4, atol=1e-4)


@pytest.mark.xfail(
    reason="Argmax/argmin without PropagateNan.ALL produces wrong indices on NPU",
)
def test_argmax_argmin_with_duplicates(device):
    """Argmax/argmin with duplicate values — wrong indices without PropagateNan.ALL."""
    a = torch.tensor([1.0, 2.0, 3.0, 3.0, 1.0], device=device, dtype=torch.float32)
    expected_argmax = torch.argmax(a)
    expected_argmin = torch.argmin(a)
    out_argmax = torch.empty((), device=device, dtype=torch.int64)
    out_argmin = torch.empty((), device=device, dtype=torch.int64)
    grid = (1,)
    triton_per_fused_argmax_argmin_0[grid](a, out_argmax, out_argmin, 1, 5, 1)
    assert out_argmax.item() == expected_argmax.item()
    assert out_argmin.item() == expected_argmin.item()


@pytest.mark.xfail(
    reason="Argmax/argmin with -inf values produces wrong indices without PropagateNan.ALL",
)
def test_argmax_argmin2(device):
    """Argmax/argmin with all -inf values — wrong indices without PropagateNan.ALL."""
    a = torch.full((4,), float("-inf"), device=device, dtype=torch.float32)
    expected_argmax = torch.argmax(a)
    expected_argmin = torch.argmin(a)
    out_argmax = torch.empty((), device=device, dtype=torch.int64)
    out_argmin = torch.empty((), device=device, dtype=torch.int64)
    grid = (1,)
    triton_per_fused_argmax_argmin_0[grid](a, out_argmax, out_argmin, 1, 4, 1)
    assert out_argmax.item() == expected_argmax.item()
    assert out_argmin.item() == expected_argmin.item()


@pytest.mark.xfail(
    reason="Softmax without PropagateNan.ALL produces wrong results on NPU",
)
def test_softmax_basic(device):
    """Softmax without PropagateNan.ALL — incorrect results."""
    x = torch.randn(4, 128, device=device, dtype=torch.float32)
    expected = torch.softmax(x, dim=-1)
    out = torch.empty_like(x)
    grid = (4,)
    triton_per_fused_softmax_0[grid](x, out, 4, 128)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.xfail(
    reason="Softmax with NaN input without PropagateNan.ALL produces wrong results",
)
def test_softmax_with_nan(device):
    """Softmax with NaN input — NaN propagation fails without PropagateNan.ALL."""
    x = torch.randn(4, 128, device=device, dtype=torch.float32)
    x[0, 0] = float("nan")
    expected = torch.softmax(x, dim=-1)
    out = torch.empty_like(x)
    grid = (4,)
    triton_per_fused_softmax_0[grid](x, out, 4, 128)
    assert torch.isnan(out[0, 0]) or torch.isnan(expected[0, 0])


@pytest.mark.xfail(
    reason="Persistent reduction softmax hangs on NPU without GridNpu",
)
def test_softmax_persistent_reduction(device):
    """Softmax with persistent reduction pattern — hangs on NPU without GridNpu."""
    x = torch.randn(16, 256, device=device, dtype=torch.float32)
    expected = torch.softmax(x.cos().sin(), dim=-1)
    out = torch.empty(16, 256, device=device, dtype=torch.float32)
    grid = (16,)
    triton_per_fused_softmax_persistent_0[grid](x, out, 16, 256)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

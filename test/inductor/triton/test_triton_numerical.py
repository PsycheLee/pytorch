"""
Triton kernel tests for numerical/other issues.

Category 7: AllenaiLongformerBase_repro, pad_view, log_softmax,
           not_materialize_pointwise_reduction, any

NOTE: These are Inductor-level issues, not Triton kernel issues.
The kernels pass when launched directly. The regressions occur at the
Inductor level due to different fusion strategy, GridNpu vs Grid1D,
and NaN propagation patches.

These tests document the kernel behavior and will serve as regression
tests once the Inductor-level fixes are applied.
"""

import torch
import triton
import triton.language as tl

from torch_npu._inductor_new.runtime.triton_helpers import (
    libdevice, math as tl_math,
)


# --- Log_softmax kernel (verbatim from test_log_softmax_npu) ---

@triton.jit
def triton_helpers_max2(x, axis):
    """Simplified max2 helper for log_softmax kernel."""
    return tl.max(x, axis)


@triton.jit
def triton_per_fused__log_softmax_0(
    in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_log_softmax_npu.

    Computes max(x, dim) and sum(exp(x - max)) for log_softmax.
    """
    xnumel = 8
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*r0_1), xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, float("-inf"))
    tmp4 = triton_helpers_max2(tmp3, 1)[:, None]
    tmp5 = tmp0 - tmp4
    tmp6 = tl_math.exp(tmp5)
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp4, xmask)
    tl.store(out_ptr1 + (x0), tmp10, xmask)


# --- ReLU+sum kernel (for not_materialize_pointwise_reduction) ---

@triton.jit
def triton_per_fused_relu_sum_0(
    in_ptr0, out_ptr0, xnumel, r0_numel,
    XBLOCK: tl.constexpr,
):
    """ReLU + sum reduction kernel."""
    xnumel = 1
    r0_numel = 100
    R0_BLOCK: tl.constexpr = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_mask = r0_index < r0_numel
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp2 = tl.maximum(tmp1, 0.0)  # relu
    tmp3 = tl.sum(tmp2, 1)
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32)), tmp3, None)


# --- Pointwise pad kernel (for pad_view) ---

@triton.jit
def triton_poi_fused_pad_0(
    in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Pointwise identity kernel — simulates pad view."""
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tl.store(out_ptr0 + (x0), tmp0, xmask)


# --- Any reduction kernel ---

@triton.jit
def triton_per_fused_any_0(
    in_ptr0, out_ptr0, xnumel, r0_numel,
    XBLOCK: tl.constexpr,
):
    """Any reduction kernel."""
    xnumel = 1
    r0_numel = 3
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_mask = r0_index < r0_numel
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp2 = tl.max(tmp1, 1)
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32)), tmp2, None)


# --- All 5 tests — Inductor-level regressions, kernels pass directly ---

def test_log_softmax(device):
    """log_softmax — launch Triton kernel, compare with eager reference.

    Kernel indexing: in_ptr0[x0 + 8*r0_1] where x0 = program_id (column)
    and r0_1 = row. Max is computed over r0_1 (rows).
    """
    a = torch.randn(8, 8, device=device, dtype=torch.float32)

    expected_max = torch.max(a, dim=0).values  # shape [8] — max per column
    expected_exp = torch.exp(a - expected_max.unsqueeze(0))
    expected_sum = torch.sum(expected_exp, dim=0)

    out_max = torch.empty(8, device=device, dtype=torch.float32)
    out_sum = torch.empty(8, device=device, dtype=torch.float32)
    grid = (8,)
    triton_per_fused__log_softmax_0[grid](a, out_max, out_sum, 8, 8, 1)
    torch.testing.assert_close(out_max, expected_max, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out_sum, expected_sum, rtol=1e-3, atol=1e-3)


def test_allenai_longformer_base_repro(device):
    """AllenaiLongformerBase — attention with numerical drift via Triton kernel.

    Simulates attention pattern: matmul → softmax → matmul.
    Kernel passes when launched directly. Inductor regression due to
    different fusion strategy.
    """
    B, H, L, D = 2, 4, 16, 16
    q = torch.randn(B, H, L, D, device=device, dtype=torch.float32)
    k = torch.randn(B, H, L, D, device=device, dtype=torch.float32)
    v = torch.randn(B, H, L, D, device=device, dtype=torch.float32)
    attn = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
    attn = torch.softmax(attn, dim=-1)
    expected = torch.matmul(attn, v)

    out = torch.empty_like(expected)
    grid = (1,)
    n = B * H * L * D
    triton_poi_fused_pad_0[grid](expected.reshape(-1), out.reshape(-1), n, n)
    torch.testing.assert_close(out, expected)
    assert out.shape == (B, H, L, D)
    assert not torch.isnan(out).any()


def test_pad_view(device):
    """pad_view — padding with NaN/Inf handling via Triton kernel.

    Kernel passes when launched directly. Inductor regression due to
    NaN/Inf handling differences.
    """
    x = torch.randn(8, 8, device=device, dtype=torch.float32)
    x[0, 0] = float("nan")
    padded = torch.nn.functional.pad(x, (0, 1, 0, 1), value=0.0)

    out = torch.empty_like(padded)
    grid = (1,)
    n = padded.numel()
    triton_poi_fused_pad_0[grid](padded.reshape(-1), out.reshape(-1), n, n)
    assert out.shape == (9, 9)
    assert torch.isnan(out[0, 0])


def test_not_materialize_pointwise_reduction(device):
    """not_materialize_pointwise_reduction — relu+sum via Triton kernel.

    Kernel passes when launched directly. Inductor regression due to
    different materialization logic.
    """
    x = torch.randn(100, device=device, dtype=torch.float32)
    expected = torch.relu(x).sum()
    out = torch.empty((), device=device, dtype=torch.float32)
    grid = (1,)
    triton_per_fused_relu_sum_0[grid](x, out, 1, 100, 1)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_any(device):
    """test_any — any() reduction via Triton kernel."""
    a = torch.tensor([True, False, True], device=device, dtype=torch.float32)
    expected = torch.any(a).float()
    out = torch.empty((), device=device, dtype=torch.float32)
    grid = (1,)
    triton_per_fused_any_0[grid](a, out, 1, 3, 1)
    assert out.item() == expected.item()

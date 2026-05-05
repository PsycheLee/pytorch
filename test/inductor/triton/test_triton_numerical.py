"""
Triton kernel tests for numerical/other issues.

Category 7: AllenaiLongformerBase_repro, pad_view, log_softmax,
           not_materialize_pointwise_reduction, any

These tests fail due to combination of NaN propagation, fusion strategy,
and GridNpu differences.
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
    """Verbatim kernel from test_log_softmax_npu."""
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


def test_allenai_longformer_base_repro(device):
    """AllenaiLongformerBase — attention with numerical drift."""
    # Simplified attention pattern
    B, H, L, D = 2, 4, 16, 16
    q = torch.randn(B, H, L, D, device=device, dtype=torch.float32)
    k = torch.randn(B, H, L, D, device=device, dtype=torch.float32)
    v = torch.randn(B, H, L, D, device=device, dtype=torch.float32)
    attn = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
    attn = torch.softmax(attn, dim=-1)
    result = torch.matmul(attn, v)
    assert result.shape == (B, H, L, D)
    assert not torch.isnan(result).any()


def test_pad_view(device):
    """pad_view — padding with NaN/Inf handling."""
    x = torch.randn(8, 8, device=device, dtype=torch.float32)
    x[0, 0] = float("nan")
    padded = torch.nn.functional.pad(x, (0, 1, 0, 1), value=0.0)
    assert padded.shape == (9, 9)
    assert torch.isnan(padded[0, 0])


def test_log_softmax(device):
    """log_softmax — multiple log_softmax on different dims."""
    import torch.nn.functional as F
    a = torch.randn(8, 8, device=device, dtype=torch.float32)
    b = torch.randn(8, 8, device=device, dtype=torch.float32)
    r1 = F.log_softmax(a + b, -1)
    r2 = F.log_softmax(a, 0)
    r3 = F.log_softmax(b, 1)
    assert r1.shape == a.shape
    assert r2.shape == a.shape
    assert r3.shape == b.shape


def test_not_materialize_pointwise_reduction(device):
    """not_materialize_pointwise_reduction — materialization logic."""
    x = torch.randn(100, device=device, dtype=torch.float32)
    result = torch.relu(x).sum()
    assert result.shape == torch.Size([])


def test_any(device):
    """test_any — any() reduction."""
    a = torch.tensor([True, False, True], device=device)
    b = torch.tensor([False, False, False], device=device)
    assert torch.any(a).item() is True
    assert torch.any(b).item() is False

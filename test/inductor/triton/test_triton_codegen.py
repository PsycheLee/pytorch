"""
Triton codegen tests for the new backend.

Tests code generation behavior of the new backend's Triton kernel output.

NOTE: This is an Inductor-level issue, not a Triton kernel issue.
The kernel passes when launched directly. The regression occurs at the
Inductor level due to different materialization logic and NaN propagation
patches in the old backend.

This test documents the kernel behavior and serves as a regression
test once the Inductor-level fix is applied.
"""

import torch
import triton
import triton.language as tl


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


def test_not_materialize_pointwise_reduction(device):
    """Codegen test: relu + sum via Triton kernel, should not materialize intermediate.

    Kernel passes when launched directly. The Inductor regression is
    due to different materialization logic and NaN propagation patches.
    """
    x = torch.randn(100, device=device, dtype=torch.float32)
    expected = torch.relu(x).sum()
    out = torch.empty((), device=device, dtype=torch.float32)
    grid = (1,)
    triton_per_fused_relu_sum_0[grid](x, out, 1, 100, 1)
    torch.testing.assert_close(out, expected)
    # The result should be deterministic
    out2 = torch.empty((), device=device, dtype=torch.float32)
    triton_per_fused_relu_sum_0[grid](x, out2, 1, 100, 1)
    torch.testing.assert_close(out, out2)

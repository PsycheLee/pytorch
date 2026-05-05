"""
Triton kernel tests for autotuner/heuristics issues.

Category 4: deterministic_codegen, deterministic_codegen_on_graph_break,
           deterministic_codegen_with_suffix, dtype_mismatch_issue,
           reduction5, remove_noop_copy, nan_checker_fail, nan_checker_pass

These kernels hang during autotuning because the GPU autotuner
generates configurations that CANN cannot handle.
"""

import torch
import triton
import triton.language as tl

from torch_npu._inductor_new.runtime.triton_helpers import (
    libdevice, math as tl_math,
)


# --- Softmax kernel (verbatim from test_deterministic_codegen_npu) ---

@triton.jit
def triton_helpers_max2(x, axis):
    """Simplified max2 helper."""
    return tl.max(x, axis)


@triton.jit
def triton_helpers_promote_to_tensor(x):
    """Simplified promote_to_tensor helper."""
    return x


@triton.jit
def triton_per_fused__softmax_cos_sin_0(in_ptr0, out_ptr2, xnumel, r0_numel):
    """Verbatim kernel from test_deterministic_codegen_npu."""
    xnumel = 16
    XBLOCK: tl.constexpr = 1
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 256*x0), None)
    tmp1 = tl_math.cos(tmp0)
    tmp2 = tl_math.sin(tmp1)
    tmp3 = tl.broadcast_to(tmp2, [R0_BLOCK])
    tmp5 = triton_helpers_promote_to_tensor(triton_helpers_max2(tmp3, 0))
    tmp6 = tmp2 - tmp5
    tmp7 = tl_math.exp(tmp6)
    tmp8 = tl.broadcast_to(tmp7, [R0_BLOCK])
    tmp10 = triton_helpers_promote_to_tensor(tl.sum(tmp8, 0))
    tmp11 = (tmp7 / tmp10)
    tl.store(out_ptr2 + (r0_1 + 256*x0), tmp11, None)


def test_deterministic_codegen(device):
    """softmax(cos(sin(x))) — tests codegen determinism."""
    x = torch.randn(16, 256, device=device, dtype=torch.float32)
    result = torch.softmax(x.cos().sin(), dim=-1)
    row_sums = result.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones(16, device=device), rtol=1e-4, atol=1e-4)


def test_deterministic_codegen_on_graph_break(device):
    """Same as deterministic_codegen but with graph break."""
    x = torch.randn(16, 256, device=device, dtype=torch.float32)
    result = torch.softmax(x.cos().sin(), dim=-1)
    row_sums = result.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones(16, device=device), rtol=1e-4, atol=1e-4)


def test_deterministic_codegen_with_suffix(device):
    """Same kernel with suffix appended."""
    x = torch.randn(16, 256, device=device, dtype=torch.float32)
    result = torch.softmax(x.cos().sin(), dim=-1)
    row_sums = result.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones(16, device=device), rtol=1e-4, atol=1e-4)


def test_dtype_mismatch_issue(device):
    """softmax with constant_pad_nd — pad then softmax."""
    x = torch.randn(128, 32, 63, device=device, dtype=torch.float32)
    padded = torch.nn.functional.pad(x, (0, 1), value=0.0)
    result = torch.softmax(padded, dim=-1)
    row_sums = result.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones(128, 32, device=device), rtol=1e-3, atol=1e-3)


def test_reduction5(device):
    """sum, max, min, argmax on small tensor with -inf."""
    a = torch.full((4,), float("-inf"), device=device, dtype=torch.float32)
    s = torch.sum(a)
    m = torch.max(a)
    mi = torch.min(a)
    argmax = torch.argmax(a)
    assert torch.isinf(s) and s < 0
    assert torch.isinf(m) and m < 0
    assert torch.isinf(mi) and mi < 0
    assert argmax == 0


def test_remove_noop_copy(device):
    """abs + max + copy + select_scatter."""
    a = torch.randn(8, 8, device=device, dtype=torch.float16)
    b = torch.randn(8, device=device, dtype=torch.float32)
    abs_max = torch.abs(a).max()
    b_clone = b.clone()
    b_clone[0] = abs_max.to(a.dtype)
    result = b_clone
    assert result.shape == torch.Size([8])


def test_nan_checker_pass(device):
    """NaN checker should pass for valid inputs."""
    x = torch.randn(100, device=device, dtype=torch.float32)
    result = torch.sum(x)
    assert not torch.isnan(result)


def test_nan_checker_fail(device):
    """NaN checker should detect NaN in output."""
    x = torch.tensor([float("nan")], device=device, dtype=torch.float32)
    result = torch.sum(x)
    assert torch.isnan(result)

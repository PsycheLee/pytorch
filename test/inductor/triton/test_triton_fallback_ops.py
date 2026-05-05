"""
Triton kernel tests for ops that need fallbacks.

Category 1: sort_bool, bucketize_add_autotune, cumsum_inf,
           randint_distribution, randint_int64_mod, fmod_zero_dim,
           split_cumsum_index, split_cumprod, logcumsumexp,
           consecutive_split_cumprod

These ops crash BiShengIR compiler when fused into Triton kernels.
The fix is to make_fallback() them so they dispatch to AclNN.
"""

import torch
import triton
import triton.language as tl

from torch_npu._inductor_new.runtime.triton_helpers import (
    libdevice, math as tl_math,
)


# --- Fmod kernel (verbatim from test_fmod_zero_dim_npu) ---

@triton.jit
def triton_poi_fused_fmod_0(
    in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_fmod_zero_dim_npu."""
    xnumel = 10
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp3 = libdevice.fmod(tmp0, tmp2)
    tl.store(out_ptr0 + (x0), tmp3, xmask)


# --- Cumsum kernel (verbatim from test_cumsum_inf_npu) ---

@triton.jit
def _triton_helper_fn_add0(arg0_0, arg1_0):
    """Helper for cumsum associative scan."""
    tmp0 = arg0_0 + arg1_0
    return tmp0


@triton.jit
def triton_per_fused_cumsum_0(
    in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK: tl.constexpr,
):
    """Verbatim kernel from test_cumsum_inf_npu."""
    xnumel = 2
    r0_numel = 100
    R0_BLOCK: tl.constexpr = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 100*x0), xmask & r0_mask, other=0.0)
    tmp1 = tmp0.to(tl.float64)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp3, = tl.associative_scan((tmp2,), 1, _triton_helper_fn_add0)
    tl.store(out_ptr0 + (r0_1 + 100*x0), tmp3, xmask & r0_mask)


# --- Eager-mode reference tests for all 10 fallback ops ---

def test_sort_bool(device):
    """sort_bool — sorts boolean tensors. BiShengIR crashes with 9D tensor."""
    a = torch.tensor([True, False, True, False, True], device=device)
    result = torch.sort(a)
    assert result.values.tolist() == [False, False, True, True, True]


def test_bucketize_add_autotune(device):
    """bucketize_add_autotune — bucketize then add. Causes UB overflow."""
    input = torch.randn(16, 16, 64, 64, device=device, dtype=torch.float32)
    boundaries = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device)
    add_value = torch.randint(0, 100, (16, 16, 64, 64), device=device, dtype=torch.int64)
    result = torch.bucketize(input, boundaries) + add_value
    assert result.shape == input.shape
    assert result.dtype == torch.int64


def test_cumsum_inf(device):
    """cumsum_inf — cumsum on float64 with inf values. BiShengIR doesn't support fp64."""
    x = torch.full((2, 100), float("inf"), device=device, dtype=torch.float64)
    result = torch.cumsum(x, dim=-1)
    assert result.shape == x.shape
    assert torch.isinf(result[:, -1]).all()


def test_randint_distribution(device):
    """randint_distribution — generates 1M random ints. BiShengIR compiler crash."""
    result = torch.randint(0, 3221225472, (1000000,), device=device)
    assert result.shape == torch.Size([1000000])
    assert (result >= 0).all() and (result < 3221225472).all()


def test_randint_int64_mod(device):
    """randint_int64_mod — randint then mod. BiShengIR crash."""
    result = torch.randint(-5, 5, (20,), device=device, dtype=torch.int64) % 10
    assert result.shape == torch.Size([20])
    assert (result >= 0).all()


def test_fmod_zero_dim(device):
    """fmod_zero_dim — fmod with scalar divisor. linalg.map legalization failure."""
    a = torch.randn(10, device=device, dtype=torch.float32)
    b = torch.tensor(2.0, device=device, dtype=torch.float32)
    result = torch.fmod(a, b)
    assert result.shape == a.shape
    # Verify against eager reference
    expected = torch.fmod(a.cpu(), b.cpu())
    torch.testing.assert_close(result.cpu(), expected)


def test_split_cumsum_index(device):
    """split_cumsum_index — cumsum with index. BiShengIR crash."""
    a = torch.randn(100, device=device, dtype=torch.float32)
    indices = torch.arange(100, device=device, dtype=torch.int64)
    result = torch.cumsum(a, dim=0)
    assert result.shape == a.shape


def test_split_cumprod(device):
    """split_cumprod — cumprod. arith.bitcast type incompatibility."""
    a = torch.randn(100, device=device, dtype=torch.float32)
    result = torch.cumprod(a, dim=0)
    assert result.shape == a.shape


def test_consecutive_split_cumprod(device):
    """consecutive_split_cumprod — two cumprod + add. Type incompatibility."""
    a = torch.randn(10000, device=device, dtype=torch.float32)
    b = torch.randn(10000, device=device, dtype=torch.float64)
    result = torch.cumprod(a, 0) + torch.cumprod(b, 0)
    assert result.shape == torch.Size([10000])


def test_logcumsumexp(device):
    """logcumsumexp — log of cumsum of exp. Not in CANN."""
    x = torch.randn(100, device=device, dtype=torch.float32)
    result = torch.logcumsumexp(x, dim=0)
    assert result.shape == x.shape

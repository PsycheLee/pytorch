# Triton Libdevice Support Tracking Tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite `test/inductor/triton/test_triton_libdevice.py` with ~48 dedicated test methods that pass when triton-ascend supports a libdevice function and fail when it doesn't.

**Architecture:** Single test file. Each libdevice function gets one `@triton.jit` kernel + one `test_<func>` method. Tests verify numerical correctness against PyTorch CPU references. No decorators, no skipping — pure pass/fail.

**Tech Stack:** pytest, Triton JIT, triton-ascend libdevice, PyTorch CPU references

---

### File Structure

- **Modify:** `test/inductor/triton/test_triton_libdevice.py` — complete rewrite, replace all hand-written verbatim kernels with clean per-function tests

### Task 1: Rewrite `test_triton_libdevice.py` with all libdevice function tests

**Files:**
- Modify: `test/inductor/triton/test_triton_libdevice.py`

- [ ] **Step 1: Write the complete test file**

Replace the entire `test/inductor/triton/test_triton_libdevice.py` with the following content:

```python
"""Triton libdevice support tracking tests.

Tests every libdevice.xxx() function used by PyTorch's GPU Triton codegen
to verify triton-ascend support on NPU. Each function gets a dedicated test
that passes when supported and fails when unsupported.

Source of truth: torch/_inductor/codegen/triton.py (libdevice calls)
                  torch/_inductor/codegen/common.py (pointwise_overrides_data)
                  torch_npu/_inductor_new/runtime/triton_helpers.py (NPU helpers)
"""

import pytest
import torch
import triton
import triton.language as tl

from torch_npu._inductor_new.runtime.triton_helpers import (
    libdevice,
)

NUMEL = 64
BLOCK = 64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_kernel(kernel, args, grid=(1,), block=BLOCK):
    """Run a Triton kernel with the given arguments."""
    kernel[grid](*args, NUMEL, block)


def run_and_compare(kernel, args, expected, rtol=1e-4, atol=1e-4):
    """Run a kernel and compare output against expected CPU tensor."""
    run_kernel(kernel, args)
    out = args[-1]  # last arg is always the output pointer
    torch.testing.assert_close(out.cpu(), expected, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Single-arg: basic math
# ---------------------------------------------------------------------------

@triton.jit
def _abs_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.abs(tl.load(inp + i, m)), m)

def test_abs(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_abs_kernel, (x, out), torch.abs(x.cpu()))


@triton.jit
def _exp_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.exp(tl.load(inp + i, m)), m)

def test_exp(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32) * 0.5
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_exp_kernel, (x, out), torch.exp(x.cpu()))


@triton.jit
def _exp2_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.exp2(tl.load(inp + i, m)), m)

def test_exp2(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_exp2_kernel, (x, out), torch.exp2(x.cpu()))


@triton.jit
def _expm1_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.expm1(tl.load(inp + i, m)), m)

def test_expm1(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32) * 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_expm1_kernel, (x, out), torch.expm1(x.cpu()))


@triton.jit
def _log_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.log(tl.load(inp + i, m)), m)

def test_log(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_log_kernel, (x, out), torch.log(x.cpu()))


@triton.jit
def _log10_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.log10(tl.load(inp + i, m)), m)

def test_log10(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_log10_kernel, (x, out), torch.log10(x.cpu()))


@triton.jit
def _log1p_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.log1p(tl.load(inp + i, m)), m)

def test_log1p(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32) * 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_log1p_kernel, (x, out), torch.log1p(x.cpu()))


@triton.jit
def _log2_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.log2(tl.load(inp + i, m)), m)

def test_log2(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_log2_kernel, (x, out), torch.log2(x.cpu()))


@triton.jit
def _sqrt_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.sqrt(tl.load(inp + i, m)), m)

def test_sqrt(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_sqrt_kernel, (x, out), torch.sqrt(x.cpu()))


@triton.jit
def _rsqrt_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.rsqrt(tl.load(inp + i, m)), m)

def test_rsqrt(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_rsqrt_kernel, (x, out), torch.rsqrt(x.cpu()))


@triton.jit
def _lgamma_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.lgamma(tl.load(inp + i, m)), m)

def test_lgamma(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_lgamma_kernel, (x, out), torch.lgamma(x.cpu()))


@triton.jit
def _floor_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.floor(tl.load(inp + i, m)), m)

def test_floor(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_floor_kernel, (x, out), torch.floor(x.cpu()))


@triton.jit
def _ceil_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.ceil(tl.load(inp + i, m)), m)

def test_ceil(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_ceil_kernel, (x, out), torch.ceil(x.cpu()))


@triton.jit
def _trunc_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.trunc(tl.load(inp + i, m)), m)

def test_trunc(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_trunc_kernel, (x, out), torch.trunc(x.cpu()))


@triton.jit
def _nearbyint_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.nearbyint(tl.load(inp + i, m)), m)

def test_nearbyint(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_nearbyint_kernel, (x, out), torch.round(x.cpu()))


@triton.jit
def _llrint_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.llrint(tl.load(inp + i, m)), m)

def test_llrint(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.int64)
    run_kernel(_llrint_kernel, (x, out))
    expected = torch.round(x.cpu()).to(torch.int64)
    torch.testing.assert_close(out.cpu(), expected)


@triton.jit
def _erf_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.erf(tl.load(inp + i, m)), m)

def test_erf(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_erf_kernel, (x, out), torch.erf(x.cpu()))


@triton.jit
def _erfc_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.erfc(tl.load(inp + i, m)), m)

def test_erfc(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_erfc_kernel, (x, out), torch.erfc(x.cpu()))


@triton.jit
def _erfinv_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.erfinv(tl.load(inp + i, m)), m)

def test_erfinv(device):
    x = torch.rand(NUMEL, device=device, dtype=torch.float32) * 0.98 + 0.01  # (0.01, 0.99)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_erfinv_kernel, (x, out), torch.erfinv(x.cpu()))


# ---------------------------------------------------------------------------
# Single-arg: trigonometric
# ---------------------------------------------------------------------------

@triton.jit
def _cos_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.cos(tl.load(inp + i, m)), m)

def test_cos(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_cos_kernel, (x, out), torch.cos(x.cpu()))


@triton.jit
def _cosh_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.cosh(tl.load(inp + i, m)), m)

def test_cosh(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32) * 0.5
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_cosh_kernel, (x, out), torch.cosh(x.cpu()))


@triton.jit
def _sin_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.sin(tl.load(inp + i, m)), m)

def test_sin(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_sin_kernel, (x, out), torch.sin(x.cpu()))


@triton.jit
def _sinh_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.sinh(tl.load(inp + i, m)), m)

def test_sinh(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32) * 0.5
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_sinh_kernel, (x, out), torch.sinh(x.cpu()))


@triton.jit
def _tan_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.tan(tl.load(inp + i, m)), m)

def test_tan(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32) * 0.5
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_tan_kernel, (x, out), torch.tan(x.cpu()))


@triton.jit
def _tanh_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.tanh(tl.load(inp + i, m)), m)

def test_tanh(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_tanh_kernel, (x, out), torch.tanh(x.cpu()))


@triton.jit
def _acos_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.acos(tl.load(inp + i, m)), m)

def test_acos(device):
    x = torch.rand(NUMEL, device=device, dtype=torch.float32) * 1.98 - 0.99  # [-0.99, 0.99]
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_acos_kernel, (x, out), torch.acos(x.cpu()))


@triton.jit
def _acosh_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.acosh(tl.load(inp + i, m)), m)

def test_acosh(device):
    x = torch.rand(NUMEL, device=device, dtype=torch.float32) + 1.0  # [1, 2]
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_acosh_kernel, (x, out), torch.acosh(x.cpu()))


@triton.jit
def _asin_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.asin(tl.load(inp + i, m)), m)

def test_asin(device):
    x = torch.rand(NUMEL, device=device, dtype=torch.float32) * 1.98 - 0.99  # [-0.99, 0.99]
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_asin_kernel, (x, out), torch.asin(x.cpu()))


@triton.jit
def _asinh_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.asinh(tl.load(inp + i, m)), m)

def test_asinh(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_asinh_kernel, (x, out), torch.asinh(x.cpu()))


@triton.jit
def _atan_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.atan(tl.load(inp + i, m)), m)

def test_atan(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_atan_kernel, (x, out), torch.atan(x.cpu()))


@triton.jit
def _atanh_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.atanh(tl.load(inp + i, m)), m)

def test_atanh(device):
    x = torch.rand(NUMEL, device=device, dtype=torch.float32) * 1.98 - 0.99  # [-0.99, 0.99]
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_atanh_kernel, (x, out), torch.atanh(x.cpu()))


# ---------------------------------------------------------------------------
# Two-arg functions
# ---------------------------------------------------------------------------

@triton.jit
def _atan2_kernel(in_a, in_b, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.atan2(tl.load(in_a + i, m), tl.load(in_b + i, m)), m)

def test_atan2(device):
    a = torch.randn(NUMEL, device=device, dtype=torch.float32)
    b = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_atan2_kernel, (a, b, out), torch.atan2(a.cpu(), b.cpu()))


@triton.jit
def _copysign_kernel(in_a, in_b, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.copysign(tl.load(in_a + i, m), tl.load(in_b + i, m)), m)

def test_copysign(device):
    a = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32))
    b = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_copysign_kernel, (a, b, out), torch.copysign(a.cpu(), b.cpu()))


@triton.jit
def _hypot_kernel(in_a, in_b, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.hypot(tl.load(in_a + i, m), tl.load(in_b + i, m)), m)

def test_hypot(device):
    a = torch.randn(NUMEL, device=device, dtype=torch.float32)
    b = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_hypot_kernel, (a, b, out), torch.hypot(a.cpu(), b.cpu()))


@triton.jit
def _fmod_kernel(in_a, in_b, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.fmod(tl.load(in_a + i, m), tl.load(in_b + i, m)), m)

def test_fmod(device):
    a = torch.randn(NUMEL, device=device, dtype=torch.float32)
    b = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_fmod_kernel, (a, b, out), torch.fmod(a.cpu(), b.cpu()))


@triton.jit
def _pow_kernel(in_a, in_b, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.pow(tl.load(in_a + i, m), tl.load(in_b + i, m)), m)

def test_pow(device):
    a = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    b = torch.randn(NUMEL, device=device, dtype=torch.float32) * 0.5
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_pow_kernel, (a, b, out), torch.pow(a.cpu(), b.cpu()))


@triton.jit
def _nextafter_kernel(in_a, in_b, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.nextafter(tl.load(in_a + i, m), tl.load(in_b + i, m)), m)

def test_nextafter(device):
    a = torch.randn(NUMEL, device=device, dtype=torch.float32)
    b = a + torch.randn(NUMEL, device=device, dtype=torch.float32) * 1e-5
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_nextafter_kernel, (a, b, out), torch.nextafter(a.cpu(), b.cpu()))


# ---------------------------------------------------------------------------
# Three-arg functions
# ---------------------------------------------------------------------------

@triton.jit
def _fma_kernel(in_a, in_b, in_c, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.fma(tl.load(in_a + i, m), tl.load(in_b + i, m), tl.load(in_c + i, m)), m)

def test_fma(device):
    a = torch.randn(NUMEL, device=device, dtype=torch.float32)
    b = torch.randn(NUMEL, device=device, dtype=torch.float32)
    c = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_fma_kernel, (a, b, c, out), torch.fma(a.cpu(), b.cpu(), c.cpu()))


# ---------------------------------------------------------------------------
# Predicate functions
# ---------------------------------------------------------------------------

@triton.jit
def _isinf_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.isinf(tl.load(inp + i, m)), m)

def test_isinf(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.bool)
    run_kernel(_isinf_kernel, (x, out))
    expected = torch.isinf(x.cpu())
    torch.testing.assert_close(out.cpu(), expected)


@triton.jit
def _isnan_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.isnan(tl.load(inp + i, m)), m)

def test_isnan(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.bool)
    run_kernel(_isnan_kernel, (x, out))
    expected = torch.isnan(x.cpu())
    torch.testing.assert_close(out.cpu(), expected)


@triton.jit
def _signbit_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.signbit(tl.load(inp + i, m)), m)

def test_signbit(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.bool)
    run_kernel(_signbit_kernel, (x, out))
    expected = torch.signbit(x.cpu())
    torch.testing.assert_close(out.cpu(), expected)


# ---------------------------------------------------------------------------
# Special math (from pointwise_overrides_data)
# ---------------------------------------------------------------------------

@triton.jit
def _j0_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.j0(tl.load(inp + i, m)), m)

def test_j0(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_j0_kernel, (x, out), torch.special.bessel_j0(x.cpu()))


@triton.jit
def _j1_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.j1(tl.load(inp + i, m)), m)

def test_j1(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_j1_kernel, (x, out), torch.special.bessel_j1(x.cpu()))


@triton.jit
def _y0_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.y0(tl.load(inp + i, m)), m)

def test_y0(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_y0_kernel, (x, out), torch.special.bessel_y0(x.cpu()))


@triton.jit
def _y1_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.y1(tl.load(inp + i, m)), m)

def test_y1(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_y1_kernel, (x, out), torch.special.bessel_y1(x.cpu()))


@triton.jit
def _erfcx_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.erfcx(tl.load(inp + i, m)), m)

def test_erfcx(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_erfcx_kernel, (x, out), torch.special.erfcx(x.cpu()))


@triton.jit
def _cyl_bessel_i0_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.cyl_bessel_i0(tl.load(inp + i, m)), m)

def test_cyl_bessel_i0(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_cyl_bessel_i0_kernel, (x, out), torch.special.i0(x.cpu()))


@triton.jit
def _cyl_bessel_i1_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.cyl_bessel_i1(tl.load(inp + i, m)), m)

def test_cyl_bessel_i1(device):
    x = torch.randn(NUMEL, device=device, dtype=torch.float32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_and_compare(_cyl_bessel_i1_kernel, (x, out), torch.special.i1(x.cpu()))


# ---------------------------------------------------------------------------
# NPU helper functions (from triton_helpers.py)
# ---------------------------------------------------------------------------

@triton.jit
def _ilogb_kernel(inp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.ilogb(tl.load(inp + i, m)), m)

def test_ilogb(device):
    x = torch.abs(torch.randn(NUMEL, device=device, dtype=torch.float32)) + 0.1
    out = torch.empty(NUMEL, device=device, dtype=torch.int32)
    run_kernel(_ilogb_kernel, (x, out))
    import math
    expected = torch.tensor([math.frexp(v)[1] - 1 for v in x.cpu().tolist()], dtype=torch.int32)
    torch.testing.assert_close(out.cpu(), expected)


@triton.jit
def _ldexp_kernel(inp, exp, out, xnumel, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    m = i < xnumel
    tl.store(out + i, libdevice.ldexp(tl.load(inp + i, m), tl.load(exp + i, m)), m)

def test_ldexp(device):
    a = torch.randn(NUMEL, device=device, dtype=torch.float32)
    b = torch.randint(-5, 5, (NUMEL,), device=device, dtype=torch.int32)
    out = torch.empty(NUMEL, device=device, dtype=torch.float32)
    run_kernel(_ldexp_kernel, (a, b, out))
    expected = torch.ldexp(a.cpu(), b.cpu().to(torch.float32))
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-4)
```

- [ ] **Step 2: Run the tests to verify they execute correctly**

IMPORTANT: Run from the designated virtual environment at `/root/inductor/torch-npu-test-venv`, and execute pytest from outside the project root (e.g., `/tmp`) to avoid circular dependency errors.

Run: `cd /tmp && /root/inductor/torch-npu-test-venv/bin/python -m pytest /root/torch-npu-internal/test/inductor/triton/test_triton_libdevice.py -v --tb=short 2>&1 | head -100`

Expected: Tests run and produce clear pass/fail results. Functions that triton-ascend supports should pass. Functions it doesn't support should fail with `AttributeError` or `MLIRCompilationError`.

- [ ] **Step 3: Commit**

```bash
git add test/inductor/triton/test_triton_libdevice.py
git commit -m "feat: rewrite triton libdevice tests to cover all libdevice functions

Replace hand-written verbatim kernel tests with dedicated per-function
tests for all libdevice.xxx() calls used by PyTorch GPU triton codegen.
Each test passes when supported and fails when unsupported, with no
decorators or skipif markers."
```

---
name: Triton libdevice support tracking tests
description: Replace hand-written verbatim kernel tests with dedicated per-op tests for all libdevice functions used by PyTorch GPU triton codegen
type: project
---

## Goal

Create unit tests that track triton-ascend's support status for **all** `libdevice.xxx()` functions used by PyTorch's GPU triton codegen (`torch/_inductor/codegen/triton.py`), plus the special math functions from `pointwise_overrides_data` (`torch/_inductor/codegen/common.py`) and the NPU helpers (`triton_helpers.py`). Each function gets a dedicated test method that passes when supported and fails when unsupported.

## Scope

All `libdevice.xxx()` calls found in:
- `torch/_inductor/codegen/triton.py` — main GPU triton codegen
- `torch/_inductor/codegen/common.py` — `pointwise_overrides_data` triton lambdas
- `torch_npu/_inductor_new/runtime/triton_helpers.py` — NPU-specific helpers

## Complete Function List

Deduplicated libdevice functions (~48 total), grouped by category with CPU reference mappings:

### Basic math (single-arg)

| libdevice function | PyTorch CPU reference |
|---|---|
| `abs` | `torch.abs` |
| `exp` | `torch.exp` |
| `exp2` | `torch.exp2` |
| `expm1` | `torch.expm1` |
| `log` | `torch.log` |
| `log10` | `torch.log10` |
| `log1p` | `torch.log1p` |
| `log2` | `torch.log2` |
| `sqrt` | `torch.sqrt` |
| `rsqrt` | `torch.rsqrt` |
| `lgamma` | `torch.lgamma` |
| `floor` | `torch.floor` |
| `ceil` | `torch.ceil` |
| `trunc` | `torch.trunc` |
| `nearbyint` | `torch.round` (nearest integer) |
| `llrint` | `torch.round` (long long result) |
| `erf` | `torch.erf` |
| `erfc` | `torch.erfc` |
| `erfinv` | `torch.erfinv` |
| `cos` | `torch.cos` |
| `cosh` | `torch.cosh` |
| `sin` | `torch.sin` |
| `sinh` | `torch.sinh` |
| `tan` | `torch.tan` |
| `tanh` | `torch.tanh` |
| `acos` | `torch.acos` |
| `acosh` | `torch.acosh` |
| `asin` | `torch.asin` |
| `asinh` | `torch.asinh` |
| `atan` | `torch.atan` |
| `atanh` | `torch.atanh` |

### Multi-argument functions

| libdevice function | Args | PyTorch CPU reference |
|---|---|---|
| `atan2` | (x, y) | `torch.atan2` |
| `copysign` | (x, y) | `torch.copysign` |
| `hypot` | (x, y) | `torch.hypot` |
| `fmod` | (a, b) | `torch.fmod` |
| `pow` | (a, b) | `torch.pow` |
| `fma` | (x, y, z) | `torch.fma` |
| `nextafter` | (x, y) | `torch.nextafter` |

### Predicate functions

| libdevice function | PyTorch CPU reference |
|---|---|
| `isinf` | `torch.isinf` |
| `isnan` | `torch.isnan` |
| `signbit` | `torch.signbit` |

### Special math (from pointwise_overrides_data)

| libdevice function | PyTorch CPU reference |
|---|---|
| `j0` | `torch.special.bessel_j0` |
| `j1` | `torch.special.bessel_j1` |
| `y0` | `torch.special.bessel_y0` |
| `y1` | `torch.special.bessel_y1` |
| `erfcx` | `torch.special.erfcx` |
| `cyl_bessel_i0` | `torch.special.i0` |
| `cyl_bessel_i1` | `torch.special.i1` |

### NPU helper functions (from triton_helpers.py)

| libdevice function | PyTorch CPU reference |
|---|---|
| `ilogb` | `math.frexp` exponent component |
| `ldexp` | `torch.ldexp` |

### Functions NOT tested here

These are handled by `tl.math` (triton's built-in math) rather than `libdevice`, so they are tested separately:
- `tl.math.exp`, `tl.math.floor`, `tl.math.erf`, etc. — these go through the triton language runtime, not the CANN libdevice wrapper.

## Design

### Location

All tests live in `test/inductor/triton/test_triton_libdevice.py`, replacing the existing hand-written verbatim kernel tests.

### Test Structure

Each libdevice function gets a **dedicated test method** named `test_<libdevice_func_name>`. No `@pytest.mark.parametrize`, no `@pytest.mark.xfail`, no `@pytest.mark.skipif`.

Each test:
1. Defines a minimal `@triton.jit` kernel inline that loads input → calls the libdevice function → stores output
2. Creates `torch.float32` input tensors (64 elements) on NPU
3. Launches the kernel with grid `(1,)`, block size `64`
4. Verifies numerical correctness against PyTorch's CPU reference

### Kernel Generation Pattern

Each test defines its own `@triton.jit` kernel inline:

```python
@triton.jit
def _j0_kernel(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    tmp0 = tl.load(in_ptr0 + xindex, xmask)
    tl.store(out_ptr0 + xindex, libdevice.j0(tmp0), xmask)

def test_j0(device):
    x = torch.randn(64, device=device, dtype=torch.float32)
    out = torch.empty(64, device=device, dtype=torch.float32)
    _j0_kernel[1,](x, out, 64, 64)
    expected = torch.special.bessel_j0(x.cpu())
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-4)
```

### Multi-argument Functions

Functions with 2+ args (atan2, copysign, hypot, fmod, pow, fma, nextafter) define kernels with corresponding extra input pointers.

### Predicate Functions

`isinf`, `isnan`, `signbit` return bool/int1 — tests should compare against `torch.isinf`, `torch.isnan`, `torch.signbit` CPU references.

### Input Data Considerations

- Use inputs that avoid NaN/Inf/DomainError edge cases (e.g., `torch.abs(x) + 0.1` for log functions)
- `acos`, `asin`, `atanh` need inputs in [-1, 1] (clamp to [-0.99, 0.99])
- `nextafter` needs two distinct floats

### Cleanup

Remove all existing hand-written verbatim kernels (`triton_poi_fused_*`) and their `@pytest.mark.xfail` decorated test functions from the existing file. The new tests supersede them.

### Testing

Run with: `pytest test/inductor/triton/test_triton_libdevice.py -v`

Tests should pass for supported functions and fail for unsupported ones, with clear error messages (e.g., `AttributeError: 'module' object has no attribute 'erfcx'` or `MLIRCompilationError`).

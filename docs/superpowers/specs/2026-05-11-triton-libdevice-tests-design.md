---
name: Triton libdevice support tracking tests
description: Replace hand-written verbatim kernel tests with dedicated per-op tests for all pointwise_overrides_data triton-mapped functions
type: project
---

## Goal

Create unit tests that track triton-ascend's support status for special math functions mapped to libdevice via PyTorch's `pointwise_overrides_data`. Each function gets a dedicated test method that passes when supported and fails when unsupported.

## Scope

Only functions in `pointwise_overrides_data` (from `/root/inductor/pytorch/torch/_inductor/codegen/common.py`) that have a non-None `triton` lambda — i.e., functions that map to `libdevice.xxx()` calls.

Currently these functions are:
- `bessel_j0` → `libdevice.j0`
- `bessel_j1` → `libdevice.j1`
- `bessel_y0` → `libdevice.y0`
- `bessel_y1` → `libdevice.y1`
- `erfcx` → `libdevice.erfcx`
- `fma` → `libdevice.fma`
- `i0` → `libdevice.cyl_bessel_i0`
- `i1` → `libdevice.cyl_bessel_i1`
- `modified_bessel_i0` → `libdevice.cyl_bessel_i0`
- `modified_bessel_i1` → `libdevice.cyl_bessel_i1`

## Design

### Location

All tests live in `test/inductor/triton/test_triton_libdevice.py`, replacing the existing hand-written verbatim kernel tests.

### Test Structure

Each libdevice function gets a **dedicated test method** named `test_<libdevice_func_name>`. No `@pytest.mark.parametrize`, no `@pytest.mark.xfail`, no `@pytest.mark.skipif`.

Each test:
1. Defines a minimal `@triton.jit` kernel that loads input → calls the libdevice function → stores output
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

`fma` takes 3 arguments — its test should pass 3 input tensors.

### Reference Mapping

| libdevice function | PyTorch CPU reference |
|---|---|
| `j0` | `torch.special.bessel_j0` |
| `j1` | `torch.special.bessel_j1` |
| `y0` | `torch.special.bessel_y0` |
| `y1` | `torch.special.bessel_y1` |
| `erfcx` | `torch.special.erfcx` |
| `fma` | `torch.fma` |
| `cyl_bessel_i0` | `torch.special.i0` |
| `cyl_bessel_i1` | `torch.special.i1` |

### Cleanup

Remove all existing hand-written verbatim kernels (`triton_poi_fused_*`) and their `@pytest.mark.xfail` decorated test functions from the existing file. The new tests supersede them.

### Testing

Run with: `pytest test/inductor/triton/test_triton_libdevice.py -v`

Tests should pass for supported functions and fail for unsupported ones, with clear error messages (e.g., `AttributeError: 'module' object has no attribute 'erfcx'` or `MLIRCompilationError`).

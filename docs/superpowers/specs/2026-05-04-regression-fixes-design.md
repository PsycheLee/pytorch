---
name: Regression Fixes for NPU Inductor Backend
description: Fix 42 regressions via NPUTritonKernel codegen overrides, NaN propagation, AOTI support, and DeviceCopy — no fallbacks or monkey-patches
type: project
---

# Regression Fixes for NPU Inductor Backend

## Overview

Fix 42 regressions in the new inductor backend by overriding codegen in `NPUTritonKernel`, `NPUTritonKernelOverrides`, `NPUScheduling`, and `NPUWrapperCodegen`. No fallbacks (`make_fallback`) and no monkey-patches.

## Why

The GPU (CUDA) inductor backend works because NVIDIA's Triton compiler supports all generated IR patterns and provides complete libdevice functions. The NPU uses CANN's BiShengIR compiler which has a smaller libdevice set and crashes on certain IR patterns. The fix uses PyTorch's official extension APIs to override codegen at the NPU level.

## How to apply

All changes are additive to `torch_npu/_inductor_new/`. No modifications to `torch_npu/_inductor/` or PyTorch.

## Category 1+2: Libdevice Missing Functions (15 tests)

**Problem:** CANN libdevice is missing `erfcx`, `cyl_bessel_i1`, and `nearbyint` only supports fp32.

**Fix:** Override pointwise ops in `NPUTritonKernelOverrides` (`torch_npu/_inductor_new/codegen/triton.py`):

- `erfcx` → emit `erfc(x) * exp(x * x)` using existing `erf` + `exp`
- `cyl_bessel_i1` → emit series approximation (first few terms of Bessel I1 Taylor series)
- `round` (fp64) → emit `tl.math.round(x)` instead of `libdevice.nearbyint(x)`

## Category 3: NaN Propagation (7 tests)

**Problem:** NPU's `tl.maximum`/`tl.minimum` require explicit `PropagateNan.ALL` flag for correct NaN behavior.

**Fix:** Override `maximum`/`minimum` static methods in `NPUTritonKernelOverrides` to emit:
```python
triton_helpers.maximum(a, b, tl.PropagateNan.ALL)
```
Update `triton_helpers.py` to define `maximum`/`minimum` with `PropagateNan` parameter.

## Category 4: Autotuner/Heuristics (8 tests)

**Problem:** Stock GPU autotuner generates kernel configs that hang on NPU.

**Fix:** Override `NPUScheduling.get_backend_features()` to disable persistent reductions. Set `config.triton.persistent_reductions = False` in `register_backend()`.

## Category 5: AOTI Support (5 tests)

**Problem:** `CppWrapperCpu` doesn't support NPU Triton kernels.

**Fix:** Switch `register_backend_for_device` to use `CppWrapperNpu` instead of `CppWrapperCpu`.

## Category 6: DeviceCopy (2 tests)

**Problem:** Constant tensors stay on CPU, passed to Triton kernel.

**Fix:** Override `codegen_device_copy` in `NPUWrapperCodegen` to generate explicit `.copy_()` calls.

## Category 7: Other/Numerical (5 tests)

**Problem:** Residual issues from Categories 3-5.

**Fix:** Should resolve once Categories 3-5 are fixed.

## Code Comments

All changes must include code comments explaining WHY the change is made (referencing the GPU vs NPU gap).

# New NPU Inductor Backend Design

**Date:** 2026-04-12
**Author:** [TBD]
**Status:** Draft

---

## Executive Summary

This document specifies the design for a new, simplified NPU inductor backend that reuses PyTorch's GPU Triton codegen components. The new backend follows the XPU pattern - clean extension without monkey patching - while maintaining compatibility with the existing NPU backend for comparison and fallback.

### Goals

1. **Clean Extension:** Reuse PyTorch GPU backend components; extend only where necessary
2. **No PyTorch Changes:** All modifications are in `torch_npu` only
3. **Coexistence:** New backend added alongside old backend; switch via environment variable
4. **Simplicity:** Start with minimal Triton-based implementation; extend as needed

---

## Background

### Current NPU Inductor Complexity

The current NPU inductor implementation (`torch_npu/_inductor/`) requires extensive monkey patching:

- Patches upstream scheduler (`Scheduler.fuse_nodes_once`)
- Patches codegen (`TritonKernel`, `wrapper.py`)
- Patches lowering (`make_reduction`)
- Patches runtime heuristics (`CachingAutotuner`)
- Custom `NPUIndexTritonKernel` with `tiling_axis`, `split_axis`, `directions`
- Custom `NPUCombinedScheduling`, `NPUWrapperCodeGen`

This complexity makes maintenance difficult and diverges significantly from upstream.

### XPU Pattern Reference

Intel's XPU backend achieves clean extension with minimal code:

```python
# torch/_inductor/codegen/xpu/device_op_overrides.py
class XPUDeviceOpOverrides(DeviceOpOverrides):
    def import_get_raw_stream_as(self, name: str) -> str:
        return f"from torch._C import _xpu_getCurrentRawStream as {name}"
    def set_device(self, device_idx: int) -> str:
        return f"torch.xpu.set_device({device_idx})"
    # ... device-specific overrides

register_device_op_overrides("xpu", XPUDeviceOpOverrides())
```

And registration:
```python
# torch/_inductor/codegen/common.py
if get_scheduling_for_device("xpu") is None:
    register_backend_for_device(
        "xpu",
        TritonScheduling,      # Reuse upstream
        PythonWrapperCodegen,  # Reuse upstream
        CppWrapperGpu,         # Reuse upstream
    )
```

### PyTorch Backend Registration APIs

PyTorch provides two APIs for device backend registration:

1. **`register_device_op_overrides(device, overrides)`** - Device-specific operations (stream, synchronize, device_guard)
2. **`register_backend_for_device(device, scheduling, wrapper_codegen, cpp_wrapper_codegen)`** - Scheduling and wrapper codegen

---

## Design

### Architecture

```
torch_npu/
├── torch_npu/_inductor/           # OLD backend (unchanged)
│   └── __init__.py                # Modified to support 'new' backend selection
└── torch_npu/_inductor_new/       # NEW backend (clean extension)
    ├── __init__.py                # Backend registration entry point
    ├── device_op_overrides.py     # NPU-specific device operations
    ├── codegen/
    │   ├── __init__.py
    │   ├── scheduling.py          # NPUScheduling (extends TritonScheduling)
    │   └── triton.py              # NPUTritonKernel (extends TritonKernel)
    └── runtime/
        ├── __init__.py
        └── triton_heuristics.py   # NPU autotuning (optional)
```

### Component Specifications

#### 1. Entry Point: `__init__.py`

**Location:** `torch_npu/_inductor_new/__init__.py`

**Purpose:** Register the new backend with PyTorch inductor.

**Implementation:**
```python
"""
New NPU Inductor Backend - Clean extension of PyTorch GPU Triton backend.

Usage:
    TORCHINDUCTOR_NPU_BACKEND=new python train.py
"""

import os
import torch
from torch._inductor.codegen.common import (
    register_backend_for_device,
    register_device_op_overrides,
)

# Register device op overrides
from .device_op_overrides import NPUDeviceOpOverrides
register_device_op_overrides("npu", NPUDeviceOpOverrides())

# Register backend for device
from .codegen.scheduling import NPUScheduling
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.codegen.cuda.cpp_wrapper import CppWrapperGpu

register_backend_for_device(
    "npu",
    NPUScheduling,
    PythonWrapperCodegen,
    CppWrapperGpu,
)
```

**Key Points:**
- Uses `register_device_op_overrides` for NPU-specific device operations
- Uses `register_backend_for_device` for scheduling and wrapper codegen
- Reuses `PythonWrapperCodegen` and `CppWrapperGpu` from upstream
- No monkey patching

---

#### 2. Device Op Overrides: `device_op_overrides.py`

**Location:** `torch_npu/_inductor_new/device_op_overrides.py`

**Purpose:** Provide NPU-specific device operations (stream, synchronize, device_guard).

**Implementation:**
```python
"""NPU-specific device operation overrides for inductor codegen."""

from typing import Optional
from torch._inductor.codegen.common import DeviceOpOverrides


class NPUDeviceOpOverrides(DeviceOpOverrides):
    """Device operation overrides for NPU backend."""

    def import_get_raw_stream_as(self, name: str) -> str:
        """Import statement for getting raw stream."""
        return f"from torch._C import _npu_getCurrentRawStream as {name}"

    def set_device(self, device_idx: int) -> str:
        """Set the current NPU device."""
        return f"torch.npu.set_device({device_idx})"

    def synchronize(self) -> str:
        """Synchronize NPU device."""
        return "torch.npu.synchronize()"

    def device_guard(self, device_idx: int) -> str:
        """Context manager for device setting."""
        return f"torch.npu._DeviceGuard({device_idx})"

    def cpp_device_guard(self) -> str:
        """C++ device guard class."""
        return "at::DeviceGuard"

    def cpp_stream_guard(self) -> str:
        """C++ stream guard class."""
        return "at::StreamGuard"

    def cpp_stream_type(self) -> str:
        """C++ stream type."""
        return "c10::Stream*"

    def cpp_kernel_type(self) -> str:
        """C++ kernel type."""
        return "void*"

    def cpp_device_ptr(self) -> str:
        """C++ device pointer type."""
        return "void *"

    def kernel_header(self) -> str:
        """Additional headers for NPU kernels."""
        return ""

    def kernel_driver(self) -> str:
        """Additional driver code for NPU kernels."""
        return ""

    def cpp_getStreamFromExternal(self) -> str:
        """C++ function to get stream from external."""
        return "at::getStreamFromExternal"

    def aoti_get_stream(self) -> str:
        """AOTI function to get stream."""
        return "aoti_torch_get_current_npu_stream"

    def cpp_aoti_device_guard(self) -> str:
        """AOTI C++ device guard."""
        return "AOTINpuGuard"

    def cpp_aoti_stream_guard(self) -> str:
        """AOTI C++ stream guard."""
        return "AOTINpuStreamGuard"

    def cpp_global_scratch(self, idx: int) -> Optional[tuple[str, str]]:
        """Global scratch space for NPU."""
        return None
```

**Key Points:**
- Extends `DeviceOpOverrides` base class
- Implements all required methods for NPU device operations
- Mirrors XPU implementation pattern

---

#### 3. Triton Kernel: `codegen/triton.py`

**Location:** `torch_npu/_inductor_new/codegen/triton.py`

**Purpose:** NPU-specific Triton kernel codegen (extends upstream `TritonKernel`).

**Implementation:**
```python
"""NPU-specific Triton kernel codegen."""

import torch
from torch._inductor.codegen.triton import TritonKernel


class NPUTritonKernel(TritonKernel):
    """
    NPU-specific Triton kernel.

    Extends TritonKernel for NPU-specific behavior:
    - Memory alignment (32-byte for NPU)
    - NPU-specific kernel launch configuration
    - Future: NPU-specific indexing if needed
    """

    def __init__(self, tiling, min_elem_per_thread=0, **kwargs):
        super().__init__(tiling, min_elem_per_thread, **kwargs)
        # NPU-specific initialization
        self.index_dtype = "tl.int32"

    def get_aligned_numel(self, dtype):
        """
        NPU requires 32-byte alignment for memory access.

        Args:
            dtype: PyTorch dtype

        Returns:
            Number of elements to align to 32 bytes
        """
        byte_per_numel = {
            torch.float32: 4,
            torch.float64: 8,
            torch.float16: 2,
            torch.bfloat16: 2,
            torch.int32: 4,
            torch.int64: 8,
            torch.int16: 2,
            torch.int8: 1,
            torch.bool: 1,
        }
        bytes_per_elem = byte_per_numel.get(dtype, 4)
        return 32 // bytes_per_elem

    # Override methods only if NPU requires different behavior
    # Example: if NPU Triton has different launch configuration
    # def generate_kernel_body(self):
    #     ...
```

**Key Points:**
- Extends `TritonKernel` from upstream
- Adds 32-byte alignment support (NPU requirement)
- Override methods only when NPU-specific behavior is needed
- Default behavior delegates to parent class

---

#### 4. Scheduling: `codegen/scheduling.py`

**Location:** `torch_npu/_inductor_new/codegen/scheduling.py`

**Purpose:** NPU scheduling that uses `NPUTritonKernel`.

**Implementation:**
```python
"""NPU scheduling - delegates to TritonScheduling with NPUTritonKernel."""

from torch._inductor.codegen.triton import TritonScheduling, TritonKernel
from .triton import NPUTritonKernel


class NPUScheduling(TritonScheduling):
    """
    NPU scheduling that uses NPUTritonKernel.

    Most scheduling logic is delegated to TritonScheduling.
    Only kernel creation is overridden to use NPUTritonKernel.
    """

    def __init__(self, scheduler):
        super().__init__(scheduler)

    def make_triton_kernel(self, tiling, **kwargs) -> TritonKernel:
        """
        Create NPUTritonKernel instead of TritonKernel.

        Args:
            tiling: Tiling configuration
            **kwargs: Additional kernel arguments

        Returns:
            NPUTritonKernel instance
        """
        return NPUTritonKernel(tiling, **kwargs)
```

**Key Points:**
- Extends `TritonScheduling` from upstream
- Overrides `make_triton_kernel` to return `NPUTritonKernel`
- All other scheduling logic delegated to parent

---

#### 5. Runtime Heuristics (Optional): `runtime/triton_heuristics.py`

**Location:** `torch_npu/_inductor_new/runtime/triton_heuristics.py`

**Purpose:** NPU-specific autotuning (optional, extend if needed).

**Implementation:**
```python
"""NPU-specific autotuning heuristics."""

import torch
from torch._inductor.runtime.triton_heuristics import CachingAutotuner


class NPUCachingAutotuner(CachingAutotuner):
    """
    NPU-specific autotuning.

    Extends CachingAutotuner for NPU-specific benchmarking:
    - NPU profiler integration (if needed)
    - NPU-specific config space (if needed)
    """

    def benchmark(self):
        """
        Benchmark kernel on NPU.

        Uses NPU profiler if available, otherwise falls back to
        parent implementation.
        """
        # For now, use parent implementation
        # Future: integrate NPU profiler for accurate timing
        return super().benchmark()
```

**Key Points:**
- Optional component - only needed if NPU autotuning differs from GPU
- Default implementation delegates to parent
- Can be extended with NPU profiler integration later

---

### Wiring: Old Backend Entry Point

**Location:** `torch_npu/_inductor/__init__.py`

**Purpose:** Route to new backend based on environment variable.

**Modification:**
```python
"""
Torch NPU Inductor Backend.

Environment Variables:
    TORCHINDUCTOR_NPU_BACKEND: Backend selection
        - 'old' (default): Use existing implementation
        - 'new': Use new clean extension backend
        - 'mlir': Use MLIR-based backend (if torch_mlir available)
        - 'dvm': Use DVM-based backend
"""

import os

# Check for new backend selection FIRST
if os.getenv('TORCHINDUCTOR_NPU_BACKEND', 'old') == 'new':
    # Import new backend - it handles its own registration
    from torch_npu._inductor_new import register_backend

    # Done - new backend is registered
else:
    # Original implementation (unchanged)
    ORG_AUTOLOAD = os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    from torch._inductor.async_compile import AsyncCompile
    AsyncCompile.warm_pool()
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = ORG_AUTOLOAD

    # ... rest of original implementation ...
```

**Key Points:**
- New backend selected via `TORCHINDUCTOR_NPU_BACKEND=new`
- Default behavior unchanged (`old` backend)
- New backend registration is self-contained

---

## Usage

### Selecting Backend

```bash
# Use old backend (default)
TORCHINDUCTOR_NPU_BACKEND=old python train.py

# Use new backend
TORCHINDUCTOR_NPU_BACKEND=new python train.py

# Use MLIR backend (if available)
TORCHINDUCTOR_NPU_BACKEND=mlir python train.py
```

### Python Code (Same for Both Backends)

```python
import torch
import torch.nn as nn

model = nn.Linear(1024, 1024)
model = torch.compile(model, backend="inductor")

x = torch.randn(32, 1024, device="npu")
output = model(x)
```

### Comparison Testing

```bash
# Run with old backend
TORCHINDUCTOR_NPU_BACKEND=old python -c "
import torch
model = torch.compile(nn.Linear(1024, 1024))
x = torch.randn(32, 1024, device='npu')
out1 = model(x)
print('Old backend output shape:', out1.shape)
"

# Run with new backend
TORCHINDUCTOR_NPU_BACKEND=new python -c "
import torch
model = torch.compile(nn.Linear(1024, 1024))
x = torch.randn(32, 1024, device='npu')
out2 = model(x)
print('New backend output shape:', out2.shape)
"

# Compare outputs
python -c "
import torch
diff = (out1 - out2).abs().max()
print(f'Max difference: {diff}')
"
```

---

## Design Principles

### 1. Clean Extension

- All NPU-specific code is in `_inductor_new/`
- No monkey patching of upstream code
- Extensions are explicit class inheritance

### 2. Reuse Upstream

- `NPUScheduling` extends `TritonScheduling`
- `NPUTritonKernel` extends `TritonKernel`
- `PythonWrapperCodegen` and `CppWrapperGpu` reused directly

### 3. No PyTorch Changes

- All modifications are in `torch_npu` only
- Uses public PyTorch APIs (`register_device_op_overrides`, `register_backend_for_device`)

### 4. Backward Compatible

- Old backend unchanged
- Selected via environment variable
- Same Python API for both backends

### 5. Minimal

- Start with minimal implementation
- Extend only when NPU-specific behavior is needed
- Default behavior delegates to upstream

---

## Implementation Plan

### Phase 1: Core Backend (MVP)

1. Create `torch_npu/_inductor_new/` directory structure
2. Implement `device_op_overrides.py`
3. Implement `codegen/triton.py` (NPUTritonKernel)
4. Implement `codegen/scheduling.py` (NPUScheduling)
5. Implement `__init__.py` (registration)
6. Modify old backend `__init__.py` to support new backend selection

### Phase 2: Testing

1. Unit tests for `NPUDeviceOpOverrides`
2. Integration tests with simple models
3. Comparison tests (old vs new backend)

### Phase 3: Extensions (As Needed)

1. Add NPU-specific autotuning (`runtime/triton_heuristics.py`)
2. Extend `NPUTritonKernel` for NPU-specific codegen
3. Add NPU-specific lowering if needed

---

## Testing Strategy

### Unit Tests

```python
# test_device_op_overrides.py
def test_npu_set_device():
    overrides = NPUDeviceOpOverrides()
    assert overrides.set_device(0) == "torch.npu.set_device(0)"
    assert overrides.set_device(1) == "torch.npu.set_device(1)"

def test_npu_synchronize():
    overrides = NPUDeviceOpOverrides()
    assert overrides.synchronize() == "torch.npu.synchronize()"
```

### Integration Tests

```python
# test_new_backend.py
def test_linear_layer():
    import torch
    import torch.nn as nn

    model = nn.Linear(1024, 1024).to("npu")
    model = torch.compile(model, backend="inductor")

    x = torch.randn(32, 1024, device="npu")
    output = model(x)

    assert output.shape == (32, 1024)
```

### Comparison Tests

```python
# test_backend_comparison.py
def test_output_consistency():
    import torch
    import torch.nn as nn

    model = nn.Linear(1024, 1024)

    # Old backend
    os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'old'
    model_old = torch.compile(model, backend="inductor")
    x = torch.randn(32, 1024, device="npu")
    out_old = model_old(x)

    # New backend
    os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'new'
    model_new = torch.compile(model, backend="inductor")
    out_new = model_new(x)

    # Compare
    assert torch.allclose(out_old, out_new, atol=1e-5)
```

---

## Future Considerations

### Potential Extensions

1. **NPU Profiler Integration:** Replace default benchmarking with NPU profiler
2. **NPU-Specific Indexing:** If NPU Triton requires different indexing patterns
3. **CATLASS Support:** Add CATLASS GEMM support (currently using Triton only)
4. **NPU-Specific Lowering:** Add NPU-specific operator lowering if needed

### Known Limitations

1. **CATLASS Not Supported:** New backend uses Triton only; CATLASS GEMM not available
2. **MLIR Not Supported:** New backend uses Triton only; MLIR codegen not available
3. **NPU-Specific Optimizations:** Some NPU-specific optimizations from old backend may not be present

### Migration Path

1. Start with new backend for simple models
2. Verify correctness and performance
3. Gradually extend for NPU-specific features
4. Consider migrating to new backend as default once feature parity is achieved

---

## Appendix

### File Reference

| File | Purpose |
|------|---------|
| `torch_npu/_inductor_new/__init__.py` | Backend registration |
| `torch_npu/_inductor_new/device_op_overrides.py` | NPU device operations |
| `torch_npu/_inductor_new/codegen/triton.py` | NPUTritonKernel |
| `torch_npu/_inductor_new/codegen/scheduling.py` | NPUScheduling |
| `torch_npu/_inductor_new/runtime/triton_heuristics.py` | NPU autotuning (optional) |

### PyTorch APIs Used

| API | Purpose |
|-----|---------|
| `register_device_op_overrides` | Register device-specific operations |
| `register_backend_for_device` | Register backend for device |
| `TritonScheduling` | Base scheduling class |
| `TritonKernel` | Base kernel class |
| `PythonWrapperCodegen` | Python wrapper codegen |
| `CppWrapperGpu` | C++ wrapper codegen |

### XPU Reference

- XPU device op overrides: `torch/_inductor/codegen/xpu/device_op_overrides.py`
- XPU registration: `torch/_inductor/codegen/common.py` (line 426-432)

---

## Changelog

- **2026-04-12:** Initial design document

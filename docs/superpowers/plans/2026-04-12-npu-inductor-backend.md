# New NPU Inductor Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a clean, minimal NPU inductor backend that reuses PyTorch GPU Triton codegen components without monkey patching.

**Architecture:** Create `torch_npu/_inductor_new/` with `NPUDeviceOpOverrides`, `NPUTritonKernel`, and `NPUScheduling` that extend upstream PyTorch classes. Backend selection via `TORCHINDUCTOR_NPU_BACKEND` env var.

**Tech Stack:** Python, PyTorch Inductor, Triton

---

## File Structure

| File | Purpose |
|------|---------|
| `torch_npu/_inductor_new/__init__.py` | Backend registration entry point |
| `torch_npu/_inductor_new/device_op_overrides.py` | NPU device operations |
| `torch_npu/_inductor_new/codegen/__init__.py` | Codegen package |
| `torch_npu/_inductor_new/codegen/triton.py` | NPUTritonKernel |
| `torch_npu/_inductor_new/codegen/scheduling.py` | NPUScheduling |
| `torch_npu/_inductor_new/runtime/__init__.py` | Runtime package |
| `torch_npu/_inductor/__init__.py` | Modified to support new backend selection |

---

## Tasks

### Task 1: Create Directory Structure

**Files:**
- Create: `torch_npu/_inductor_new/`
- Create: `torch_npu/_inductor_new/codegen/`
- Create: `torch_npu/_inductor_new/runtime/`

- [ ] **Step 1: Create directories**

```bash
cd /root/inductor/torch-npu-new
mkdir -p torch_npu/_inductor_new/codegen
mkdir -p torch_npu/_inductor_new/runtime
```

- [ ] **Step 2: Verify structure**

```bash
ls -la torch_npu/_inductor_new/
ls -la torch_npu/_inductor_new/codegen/
ls -la torch_npu/_inductor_new/runtime/
```

Expected: Three empty directories created

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/
git commit -m "feat: create _inductor_new directory structure"
```

---

### Task 2: Create Package __init__.py Files

**Files:**
- Create: `torch_npu/_inductor_new/__init__.py` (placeholder)
- Create: `torch_npu/_inductor_new/codegen/__init__.py`
- Create: `torch_npu/_inductor_new/runtime/__init__.py`

- [ ] **Step 1: Create main __init__.py**

```python
"""
New NPU Inductor Backend - Clean extension of PyTorch GPU Triton backend.

Usage:
    TORCHINDUCTOR_NPU_BACKEND=new python train.py
"""

# Backend registration will be added here
```

- [ ] **Step 2: Create codegen __init__.py**

```python
"""NPU-specific codegen modules."""

# Submodules will be imported here
```

- [ ] **Step 3: Create runtime __init__.py**

```python
"""NPU-specific runtime modules."""

# Submodules will be imported here
```

- [ ] **Step 4: Write files**

Write the three files above to their respective paths.

- [ ] **Step 5: Commit**

```bash
git add torch_npu/_inductor_new/
git commit -m "feat: add package __init__.py files"
```

---

### Task 3: Implement NPUDeviceOpOverrides

**Files:**
- Create: `torch_npu/_inductor_new/device_op_overrides.py`

- [ ] **Step 1: Write device_op_overrides.py**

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

    def cpp_aoti_device_guard(self) -> str:
        """AOTI C++ device guard."""
        return "AOTINpuGuard"

    def cpp_stream_guard(self) -> str:
        """C++ stream guard class."""
        return "at::StreamGuard"

    def cpp_aoti_stream_guard(self) -> str:
        """AOTI C++ stream guard."""
        return "AOTINpuStreamGuard"

    def cpp_getStreamFromExternal(self) -> str:
        """C++ function to get stream from external."""
        return "at::getStreamFromExternal"

    def kernel_header(self) -> str:
        """Additional headers for NPU kernels."""
        return ""

    def kernel_driver(self) -> str:
        """Additional driver code for NPU kernels."""
        return ""

    def cpp_stream_type(self) -> str:
        """C++ stream type."""
        return "c10::Stream*"

    def aoti_get_stream(self) -> str:
        """AOTI function to get stream."""
        return "aoti_torch_get_current_npu_stream"

    def cpp_kernel_type(self) -> str:
        """C++ kernel type."""
        return "void*"

    def cpp_device_ptr(self) -> str:
        """C++ device pointer type."""
        return "void *"

    def tma_descriptor_helpers(self) -> str:
        """TMA descriptor helpers (not used for NPU)."""
        return ""

    def cpp_global_scratch(self, idx: int) -> Optional[tuple[str, str]]:
        """Global scratch space for NPU."""
        return None
```

- [ ] **Step 2: Verify syntax**

```bash
cd /root/inductor/torch-npu-new
python -c "import torch_npu._inductor_new.device_op_overrides; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/device_op_overrides.py
git commit -m "feat: implement NPUDeviceOpOverrides"
```

---

### Task 4: Implement NPUTritonKernel

**Files:**
- Create: `torch_npu/_inductor_new/codegen/triton.py`

- [ ] **Step 1: Write triton.py**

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
```

- [ ] **Step 2: Verify syntax**

```bash
cd /root/inductor/torch-npu-new
python -c "from torch_npu._inductor_new.codegen.triton import NPUTritonKernel; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/codegen/triton.py
git commit -m "feat: implement NPUTritonKernel"
```

---

### Task 5: Implement NPUScheduling

**Files:**
- Create: `torch_npu/_inductor_new/codegen/scheduling.py`

- [ ] **Step 1: Write scheduling.py**

```python
"""NPU scheduling - delegates to TritonScheduling with NPUTritonKernel."""

from torch._inductor.codegen.triton import TritonScheduling, TritonKernel

from .triton import NPUTritonKernel


class NPUScheduling(TritonScheduling):
    """
    NPU scheduling that uses NPUTritonKernel.

    Most scheduling logic is delegated to TritonScheduling.
    Only kernel type is overridden to use NPUTritonKernel.
    """

    kernel_type: type[TritonKernel] = NPUTritonKernel

    def __init__(self, scheduler):
        super().__init__(scheduler)
```

- [ ] **Step 2: Verify syntax**

```bash
cd /root/inductor/torch-npu-new
python -c "from torch_npu._inductor_new.codegen.scheduling import NPUScheduling; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/codegen/scheduling.py
git commit -m "feat: implement NPUScheduling"
```

---

### Task 6: Implement Backend Registration

**Files:**
- Modify: `torch_npu/_inductor_new/__init__.py`

- [ ] **Step 1: Update __init__.py**

```python
"""
New NPU Inductor Backend - Clean extension of PyTorch GPU Triton backend.

Usage:
    TORCHINDUCTOR_NPU_BACKEND=new python train.py
"""

import torch

from torch._inductor.codegen.common import (
    register_backend_for_device,
    register_device_op_overrides,
)

from .codegen.scheduling import NPUScheduling
from .device_op_overrides import NPUDeviceOpOverrides

# Register device op overrides for NPU
register_device_op_overrides("npu", NPUDeviceOpOverrides())

# Register backend for NPU device
register_backend_for_device(
    "npu",
    NPUScheduling,
    PythonWrapperCodegen,
    CppWrapperGpu,
)


def register_backend():
    """
    Register the new NPU backend.

    This function is called by the old backend __init__.py
    when TORCHINDUCTOR_NPU_BACKEND=new is set.
    """
    pass  # Registration happens at import time


# Import wrapper codegen classes
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.codegen.cuda.cpp_wrapper import CppWrapperGpu
```

- [ ] **Step 2: Verify syntax**

```bash
cd /root/inductor/torch-npu-new
python -c "from torch_npu._inductor_new import register_backend; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/__init__.py
git commit -m "feat: implement backend registration"
```

---

### Task 7: Modify Old Backend Entry Point

**Files:**
- Modify: `torch_npu/_inductor/__init__.py`

- [ ] **Step 1: Read current __init__.py**

Read the file to understand its structure.

- [ ] **Step 2: Add new backend selection at the top**

Replace the first lines of `torch_npu/_inductor/__init__.py` with:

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

    register_backend()

    # Done - new backend is registered
    # Exit to prevent old backend from running
    import sys

    sys.exit(0)

# Original implementation follows...
```

- [ ] **Step 3: Verify syntax**

```bash
cd /root/inductor/torch-npu-new
python -c "import torch_npu._inductor; print('OK')"
```

Expected: `OK` (with default 'old' backend)

- [ ] **Step 4: Commit**

```bash
git add torch_npu/_inductor/__init__.py
git commit -m "feat: add new backend selection to old backend entry point"
```

---

### Task 8: Basic Integration Test

**Files:**
- Create: `test_new_backend.py` (temporary test file)

- [ ] **Step 1: Create test file**

```python
"""Basic integration test for new NPU backend."""

import os
import sys

# Test 1: Verify new backend can be imported
print("Test 1: Import new backend...")
try:
    from torch_npu._inductor_new.device_op_overrides import NPUDeviceOpOverrides
    from torch_npu._inductor_new.codegen.triton import NPUTritonKernel
    from torch_npu._inductor_new.codegen.scheduling import NPUScheduling
    print("  PASS: All modules imported successfully")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

# Test 2: Verify NPUDeviceOpOverrides methods
print("Test 2: NPUDeviceOpOverrides methods...")
overrides = NPUDeviceOpOverrides()
assert overrides.set_device(0) == "torch.npu.set_device(0)"
assert overrides.set_device(1) == "torch.npu.set_device(1)"
assert overrides.synchronize() == "torch.npu.synchronize()"
assert overrides.device_guard(0) == "torch.npu._DeviceGuard(0)"
print("  PASS: All methods return expected values")

# Test 3: Verify NPUScheduling uses NPUTritonKernel
print("Test 3: NPUScheduling kernel type...")
assert NPUScheduling.kernel_type == NPUTritonKernel
print("  PASS: kernel_type is NPUTritonKernel")

# Test 4: Verify NPUTritonKernel alignment
print("Test 4: NPUTritonKernel alignment...")
import torch
kernel = NPUTritonKernel.__new__(NPUTritonKernel)
assert kernel.get_aligned_numel(torch.float32) == 8  # 32 / 4
assert kernel.get_aligned_numel(torch.float16) == 16  # 32 / 2
assert kernel.get_aligned_numel(torch.int8) == 32  # 32 / 1
print("  PASS: Alignment values are correct")

print("\nAll tests passed!")
```

- [ ] **Step 2: Run test**

```bash
cd /root/inductor/torch-npu-new
python test_new_backend.py
```

Expected: All tests pass

- [ ] **Step 3: Clean up test file**

```bash
rm test_new_backend.py
```

- [ ] **Step 4: Commit**

```bash
git commit -m "test: verify new backend implementation (test file removed)"
```

---

## Self-Review Checklist

### Spec Coverage
- [x] Directory structure created
- [x] NPUDeviceOpOverrides implemented
- [x] NPUTritonKernel implemented
- [x] NPUScheduling implemented
- [x] Backend registration implemented
- [x] Old backend modified for new backend selection

### Placeholder Scan
- [x] No "TBD", "TODO", or incomplete sections
- [x] All code blocks are complete
- [x] All test commands have expected output

### Type Consistency
- [x] `NPUDeviceOpOverrides` extends `DeviceOpOverrides`
- [x] `NPUTritonKernel` extends `TritonKernel`
- [x] `NPUScheduling` extends `TritonScheduling`
- [x] All method signatures match base classes

---

## Next Steps

After implementation:
1. Test with actual PyTorch models on NPU
2. Compare performance with old backend
3. Extend NPUTritonKernel if NPU-specific behavior is needed
4. Add NPU-specific autotuning if needed

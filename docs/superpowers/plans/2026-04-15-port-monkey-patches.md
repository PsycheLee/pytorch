# Port Monkey Patches to New NPU Backend - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port 4 utility monkey patches (is_gpu, has_triton, tuning_process, tuning_process_pool) from the old NPU backend to the new backend.

**Architecture:** Create a new `utils.py` file in `torch_npu/_inductor_new/` containing all 4 patch functions, then modify `__init__.py` to call them during backend registration.

**Tech Stack:** Python, PyTorch, torch_npu

---

## File Structure

| File | Action | Purpose |
|------|--------|---------|
| `torch_npu/_inductor_new/utils.py` | Create | Contains 4 patch functions |
| `torch_npu/_inductor_new/__init__.py` | Modify | Import and call patches during registration |

---

### Task 1: Create utils.py with patch functions

**Files:**
- Create: `torch_npu/_inductor_new/utils.py`

- [ ] **Step 1: Create the utils.py file**

Create `torch_npu/_inductor_new/utils.py` with the following content:

```python
"""
Utility patches for NPU inductor backend.

These patches modify PyTorch inductor internals to support NPU device.
"""

import functools
import os
from typing import Callable


def patch_is_gpu() -> None:
    """
    Add 'npu' to GPU_TYPES so NPU is treated as a GPU-type device.

    This affects code paths that check is_gpu() for decisions like:
    - Template selection (triton/catlass)
    - Autotuning backend selection
    - Memory allocation strategies
    """
    from torch._inductor.utils import GPU_TYPES
    if 'npu' not in GPU_TYPES:
        GPU_TYPES.append('npu')


def patch_has_triton() -> None:
    """
    Register NPU as a triton-supported device.

    Modifies torch.utils._triton.has_triton and torch._inductor.scheduler.has_triton
    to recognize NPU as a device that supports triton kernels.
    """
    from torch.utils._triton import has_triton_package

    @functools.lru_cache(None)
    def has_triton() -> bool:
        if not has_triton_package():
            return False

        from torch._dynamo.device_interface import get_interface_for_device

        def _return_true(device_interface) -> bool:
            return True

        def cpu_extra_check(device_interface) -> bool:
            import triton.backends
            return "cpu" in triton.backends.backends

        triton_supported_devices: dict[str, Callable] = {
            "cuda": lambda di: True,
            "xpu": _return_true,
            "cpu": cpu_extra_check,
            "npu": _return_true,
        }

        for device, extra_check in triton_supported_devices.items():
            device_interface = get_interface_for_device(device)
            if device_interface.is_available() and extra_check(device_interface):
                return True
        return False

    import torch.utils._triton
    import torch._inductor.scheduler

    torch.utils._triton.has_triton = has_triton
    torch._inductor.scheduler.has_triton = has_triton


def patch_tuning_process() -> None:
    """
    Change visible devices env var from CUDA to ASCEND.

    The autotune_process module uses CUDA_VISIBLE_DEVICES to determine
    which devices are visible for benchmarking. For NPU, we need to use
    ASCEND_RT_VISIBLE_DEVICES instead.
    """
    from torch._inductor import autotune_process
    autotune_process.CUDA_VISIBLE_DEVICES = "ASCEND_RT_VISIBLE_DEVICES"


def patch_tuning_process_pool() -> None:
    """
    Replace TuningProcessPool.get_device_list() for NPU multi-device autotuning.

    The original implementation uses torch.cuda.device_count() and
    CUDA_VISIBLE_DEVICES. This patch replaces it with torch.npu.device_count()
    and ASCEND_RT_VISIBLE_DEVICES.
    """
    import torch
    from torch._inductor.autotune_process import TuningProcessPool
    from torch._inductor import config

    def get_device_list(self) -> list:
        if not config.autotune_multi_device:
            return [None]

        count = torch.npu.device_count()

        if "ASCEND_RT_VISIBLE_DEVICES" in os.environ:
            devices = [int(d) for d in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
            if len(devices) > count:
                raise ValueError(
                    f"Specified visible devices exceed total devices: {devices}"
                )
            return devices

        return list(range(count))

    TuningProcessPool.get_device_list = get_device_list
```

- [ ] **Step 2: Verify the file was created**

Run: `ls -la torch_npu/_inductor_new/utils.py`
Expected: File exists with correct permissions

- [ ] **Step 3: Commit the new file**

```bash
git add torch_npu/_inductor_new/utils.py
git commit -m "feat: add utils.py with NPU utility patches

Add patch_is_gpu(), patch_has_triton(), patch_tuning_process(),
and patch_tuning_process_pool() to support NPU device recognition
and autotuning.

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 2: Modify __init__.py to call patches

**Files:**
- Modify: `torch_npu/_inductor_new/__init__.py`

- [ ] **Step 1: Update the imports and register_backend function**

Replace the content of `torch_npu/_inductor_new/__init__.py` with:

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
from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
from torch._inductor.graph import GraphLowering

from .codegen.scheduling import NPUScheduling
from .codegen.wrapper import NPUWrapperCodegen
from .device_op_overrides import NPUDeviceOpOverrides
from .utils import (
    patch_is_gpu,
    patch_has_triton,
    patch_tuning_process,
    patch_tuning_process_pool,
)


# Register device op overrides for NPU
register_device_op_overrides("npu", NPUDeviceOpOverrides())


def _patch_codegen_with_cpp_wrapper():
    """
    Patch GraphLowering.codegen_with_cpp_wrapper to support NPU.

    This is needed because the default implementation only handles cuda and xpu.
    """
    original_codegen_with_cpp_wrapper = GraphLowering.codegen_with_cpp_wrapper

    def npu_codegen_with_cpp_wrapper(self):
        # Add "npu" support to the device check
        if any(device in self.device_types for device in ["cuda", "xpu", "npu"]):
            return original_codegen_with_cpp_wrapper(self)
        else:
            # cpu
            return self.codegen()

    GraphLowering.codegen_with_cpp_wrapper = npu_codegen_with_cpp_wrapper


def register_backend():
    """
    Register the new NPU backend.

    This function is called by the old backend __init__.py
    when TORCHINDUCTOR_NPU_BACKEND=new is set.
    """
    # Apply utility patches first (device recognition and autotuning)
    patch_is_gpu()
    patch_has_triton()
    patch_tuning_process()
    patch_tuning_process_pool()

    # Patch GraphLowering to support NPU
    _patch_codegen_with_cpp_wrapper()

    # Register backend for NPU device using PyTorch GPU backend components
    register_backend_for_device(
        "npu",
        NPUScheduling,
        NPUWrapperCodegen,
        CppWrapperCpu,
    )
```

- [ ] **Step 2: Verify syntax is correct**

Run: `python -c "import sys; sys.path.insert(0, '.'); from torch_npu._inductor_new import register_backend; print('Import successful')"`
Expected: "Import successful" (may fail if torch_npu not installed, but should not have syntax errors)

- [ ] **Step 3: Commit the changes**

```bash
git add torch_npu/_inductor_new/__init__.py
git commit -m "feat: call utility patches during backend registration

Import and call patch_is_gpu(), patch_has_triton(),
patch_tuning_process(), and patch_tuning_process_pool()
in register_backend() to enable NPU device recognition
and autotuning support.

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 3: Run smoke test

**Files:**
- Test: `test_new_backend.py`

- [ ] **Step 1: Run the smoke test with new backend**

Run from `/tmp` directory (to avoid circular import issues):

```bash
cd /tmp
TORCHINDUCTOR_NPU_BACKEND=new python /root/inductor/torch-npu-new/test_new_backend.py
```

Expected output:
```
============================================================
NPU Inductor Backend - Smoke Test
============================================================
NPU device: Ascend910B2
NPU devices: 8

Input tensor shape: torch.Size([32, 64])
Input tensor dtype: torch.float32

--- Running Eager Mode ---
Eager output shape: torch.Size([32, 64])
Eager output dtype: torch.float32

--- Running Compiled Mode (inductor) ---
Compiled output shape: torch.Size([32, 64])
Compiled output dtype: torch.float32

--- Comparing Results ---
Max absolute difference: <small value>

============================================================
SUCCESS: Eager and compiled outputs match!
============================================================
```

- [ ] **Step 2: Verify patches are applied (optional debug check)**

Run this Python snippet to verify patches are applied:

```bash
cd /tmp
TORCHINDUCTOR_NPU_BACKEND=new python -c "
import torch
import torch._inductor.utils as inductor_utils
import torch.utils._triton as triton_utils
import torch._inductor.autotune_process as autotune_process

# Check patch_is_gpu
print('GPU_TYPES:', inductor_utils.GPU_TYPES)
assert 'npu' in inductor_utils.GPU_TYPES, 'npu should be in GPU_TYPES'

# Check patch_has_triton
print('has_triton:', triton_utils.has_triton())
assert triton_utils.has_triton(), 'has_triton should return True'

# Check patch_tuning_process
print('CUDA_VISIBLE_DEVICES env var:', autotune_process.CUDA_VISIBLE_DEVICES)
assert autotune_process.CUDA_VISIBLE_DEVICES == 'ASCEND_RT_VISIBLE_DEVICES', 'Should use ASCEND_RT_VISIBLE_DEVICES'

print('All patches verified successfully!')
"
```

Expected output:
```
GPU_TYPES: ['cuda', 'xpu', 'npu']
has_triton: True
CUDA_VISIBLE_DEVICES env var: ASCEND_RT_VISIBLE_DEVICES
All patches verified successfully!
```

- [ ] **Step 3: Document test results**

If the smoke test passes, no additional commit needed (test is already in repo).
If the smoke test fails, investigate and fix the issue before proceeding.

---

## Self-Review Checklist

- [x] **Spec coverage:** All 4 patches from the spec are implemented
  - `patch_is_gpu()` - Task 1
  - `patch_has_triton()` - Task 1
  - `patch_tuning_process()` - Task 1
  - `patch_tuning_process_pool()` - Task 1
- [x] **No placeholders:** All code is complete with no TBD/TODO
- [x] **Type consistency:** Function signatures match the spec
- [x] **Testing:** Smoke test with test_new_backend.py specified

---

## Summary

This plan covers:
1. Creating `torch_npu/_inductor_new/utils.py` with 4 patch functions
2. Modifying `torch_npu/_inductor_new/__init__.py` to call patches during registration
3. Testing with `test_new_backend.py` smoke test

Plan complete and saved to `docs/superpowers/plans/2026-04-15-port-monkey-patches.md`.

**Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**

# Port Monkey Patches to New NPU Backend - Design Specification

**Date:** 2026-04-15
**Author:** Jiong Gong
**Status:** Approved

## Overview

Port 4 essential monkey patches from the old inductor backend (`torch_npu/_inductor`) to the new backend (`torch_npu/_inductor_new`). These patches enable NPU device recognition and autotuning support.

## Scope

### In Scope

Port the following 4 patches:

| # | Patch | Purpose |
|---|-------|---------|
| 1 | `patch_is_gpu()` | Add 'npu' to `GPU_TYPES` for GPU-type device treatment |
| 2 | `patch_has_triton()` | Register NPU as triton-supported device |
| 19 | `patch_tuning_process()` | Change visible devices env var to ASCEND_RT_VISIBLE_DEVICES |
| 20 | `patch_tuning_process_pool()` | Use NPU device count for multi-device autotuning |

### Out of Scope

- Other monkey patches (codegen, scheduler, IR, etc.)
- Modifying PyTorch source code
- Changes to the old backend

## Design

### File Structure

```
torch_npu/_inductor_new/
├── __init__.py              # Modified: add patch calls during registration
├── utils.py                 # New: utility patches
├── device_op_overrides.py   # Existing
└── codegen/                 # Existing
```

### Implementation Details

#### 1. New File: `torch_npu/_inductor_new/utils.py`

Contains all 4 patch functions:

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

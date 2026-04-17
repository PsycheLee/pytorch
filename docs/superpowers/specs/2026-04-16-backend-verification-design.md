# NPU Inductor Backend Verification Feature

**Date:** 2026-04-16
**Author:** Jiong Gong
**Status:** Approved

## Overview

Add programmatic verification and logging to confirm the new NPU inductor backend is being used. This feature helps with debugging, testing, and production monitoring by providing both a query API and runtime visibility.

## Problem Statement

Currently, there is no easy way to verify that the new NPU inductor backend is actually being used when:
- Setting `TORCHINDUCTOR_NPU_BACKEND=new` environment variable
- Running compiled code with `torch.compile(backend="inductor")`
- Debugging issues to confirm which backend is active
- Writing tests that need to verify backend registration

## Solution

Combine two approaches:
1. **Programmatic check**: A `get_backend_name()` function that inspects the registered backend
2. **Runtime logging**: Debug logs when the new backend's codegen classes are initialized

## Design

### Component 1: `get_backend_name()` Function

**Location:** `torch_npu/_inductor_new/utils.py`

```python
def get_backend_name(device: str = "npu") -> str:
    """
    Get the name of the registered backend for a device.

    Args:
        device: Device type to check (default: "npu")

    Returns:
        'new' if new inductor backend is registered
        'old' if old inductor backend is registered
        'unknown' if no backend is registered for the device

    Example:
        >>> from torch_npu._inductor_new import get_backend_name
        >>> backend = get_backend_name()
        >>> assert backend == "new"
    """
    from torch._inductor.codegen.common import device_codegens

    if device not in device_codegens:
        return "unknown"

    codegen = device_codegens[device]
    # Check if the scheduling class is our NPUScheduling
    from .codegen.scheduling import NPUScheduling
    if codegen.scheduling == NPUScheduling:
        return "new"
    return "old"
```

**Key Points:**
- Pure function with no side effects
- Inspects actual registration in `device_codegens` dict
- Compares `codegen.scheduling` against `NPUScheduling` class
- Returns string for easy comparison and logging

### Component 2: Logging in Codegen Classes

**Location:** `torch_npu/_inductor_new/scheduling.py` and `torch_npu/_inductor_new/wrapper.py`

**scheduling.py:**
```python
import logging

logger = logging.getLogger(__name__)

class NPUScheduling(TritonScheduling):
    def __init__(self, scheduler: Optional[Scheduler] = None) -> None:
        super().__init__(scheduler)
        logger.debug("NPU new backend: NPUScheduling initialized")
```

**wrapper.py:**
```python
import logging

logger = logging.getLogger(__name__)

class NPUWrapperCodegen(PythonWrapperCodegen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.debug("NPU new backend: NPUWrapperCodegen initialized")
```

**Key Points:**
- Uses standard Python logging at DEBUG level
- Logs on class initialization (when backend is actively used)
- No impact on production unless logging is enabled
- Can be enabled with `TORCH_LOGS="+dynamo"` or `logging.basicConfig(level=logging.DEBUG)`

### Component 3: Export from `__init__.py`

**Location:** `torch_npu/_inductor_new/__init__.py`

```python
from .utils import (
    # ... existing imports ...
    get_backend_name,
)
```

### Component 4: Update Smoke Test

**Location:** `test_new_backend.py`

Add backend verification after importing torch_npu._inductor:

```python
# Import torch_npu._inductor to trigger backend registration
import torch_npu._inductor

# Verify the new backend is registered
from torch_npu._inductor_new import get_backend_name
backend = get_backend_name("npu")
print(f"Registered backend: {backend}")
assert backend == "new", f"Expected 'new' backend, got '{backend}'"
```

## Usage Examples

### Debugging

```python
import os
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'new'

import torch_npu._inductor
from torch_npu._inductor_new import get_backend_name

print(f"Backend: {get_backend_name()}")  # Should print "new"
```

### Testing

```python
def test_new_backend_registered():
    from torch_npu._inductor_new import get_backend_name
    assert get_backend_name() == "new"

def test_compiled_output_matches_eager():
    from torch_npu._inductor_new import get_backend_name
    assert get_backend_name() == "new", "Test requires new backend"
    # ... rest of test
```

### Production Monitoring

```python
import logging
import os

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'new'

import torch_npu._inductor
import torch

# Compile and see logs
compiled_fn = torch.compile(my_fn, backend="inductor")
output = compiled_fn(input_tensor)
```

### Smoke Test Output

```
============================================================
NPU Inductor Backend - Smoke Test
============================================================
Registered backend: new
NPU device: Ascend910B2
NPU devices: 8
...
```

## Files Modified

| File | Change |
|------|--------|
| `torch_npu/_inductor_new/utils.py` | Add `get_backend_name()` function |
| `torch_npu/_inductor_new/scheduling.py` | Add logging on initialization |
| `torch_npu/_inductor_new/wrapper.py` | Add logging on initialization |
| `torch_npu/_inductor_new/__init__.py` | Export `get_backend_name` |
| `test_new_backend.py` | Add backend verification check |

## Testing

### Unit Test for `get_backend_name()`

```python
def test_backend_detection():
    """Test that get_backend_name correctly identifies the backend."""
    import os
    from torch_npu._inductor_new import get_backend_name

    backend = get_backend_name("npu")
    expected = os.getenv("TORCHINDUCTOR_NPU_BACKEND", "old")
    assert backend == expected, f"Expected {expected}, got {backend}"
```

### Smoke Test Integration

The smoke test will now verify:
1. Backend is correctly registered (`get_backend_name() == "new"`)
2. Eager and compiled outputs match
3. No errors during compilation

## Error Handling

- If device is not registered: returns `"unknown"`
- If old backend is registered: returns `"old"`
- If new backend is registered: returns `"new"`
- No exceptions raised; function is safe to call at any time

## Backward Compatibility

- No breaking changes
- New function is additive only
- Logging is at DEBUG level (off by default)
- Existing code continues to work unchanged

## Future Enhancements

Potential future improvements:
- Add verbose mode to print backend info on every compilation
- Add metrics collection for backend usage statistics
- Add CLI flag to print backend info before running

## References

- PyTorch inductor backend registration: `torch._inductor.codegen.common.register_backend_for_device`
- Device codegens dict: `torch._inductor.codegen.common.device_codegens`
- Intel XPU backend reference: https://github.com/intel/intel-extension-for-pytorch

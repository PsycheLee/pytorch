# NPU Backend Verification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add programmatic verification and logging to confirm the new NPU inductor backend is being used.

**Architecture:** Add a `get_backend_name()` function that inspects the registered backend in `device_codegens`, and add debug logging to codegen class initializers.

**Tech Stack:** Python, PyTorch inductor, standard logging

---

## File Structure

| File | Change |
|------|--------|
| `torch_npu/_inductor_new/utils.py` | Add `get_backend_name()` function |
| `torch_npu/_inductor_new/codegen/scheduling.py` | Add logging import and log in `__init__` |
| `torch_npu/_inductor_new/codegen/wrapper.py` | Add logging import and log in `__init__` |
| `torch_npu/_inductor_new/__init__.py` | Export `get_backend_name` |
| `test_new_backend.py` | Add backend verification check |

---

### Task 1: Add `get_backend_name()` Function

**Files:**
- Modify: `torch_npu/_inductor_new/utils.py`

- [ ] **Step 1: Add the function to utils.py**

Add this function at the end of `torch_npu/_inductor_new/utils.py` (after `patch_debug_output_code`):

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

- [ ] **Step 2: Copy to installed location**

```bash
cp /root/inductor/torch-npu-new/torch_npu/_inductor_new/utils.py /root/inductor/torch-npu-test-venv/lib/python3.11/site-packages/torch_npu/_inductor_new/
```

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/utils.py
git commit -m "feat: add get_backend_name() function for backend verification

- Inspects device_codegens to determine which backend is registered
- Returns 'new', 'old', or 'unknown' based on scheduling class
- Pure function with no side effects

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 2: Add Logging to NPUScheduling

**Files:**
- Modify: `torch_npu/_inductor_new/codegen/scheduling.py`

- [ ] **Step 1: Add logging import and log statement**

Replace the content of `torch_npu/_inductor_new/codegen/scheduling.py` with:

```python
"""NPU scheduling - extends TritonScheduling with NPU-specific kernel."""

import logging

from torch._inductor.codegen.triton import TritonScheduling, TritonKernel

from .triton import NPUTritonKernel

logger = logging.getLogger(__name__)


class NPUScheduling(TritonScheduling):
    """
    NPU scheduling that extends TritonScheduling.

    Most scheduling logic is delegated to TritonScheduling.
    Only kernel type is overridden to use NPUTritonKernel.
    """

    kernel_type: type[TritonKernel] = NPUTritonKernel

    def __init__(self, scheduler):
        super().__init__(scheduler)
        logger.debug("NPU new backend: NPUScheduling initialized")
```

- [ ] **Step 2: Copy to installed location**

```bash
cp /root/inductor/torch-npu-new/torch_npu/_inductor_new/codegen/scheduling.py /root/inductor/torch-npu-test-venv/lib/python3.11/site-packages/torch_npu/_inductor_new/codegen/
```

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/codegen/scheduling.py
git commit -m "feat: add logging to NPUScheduling initialization

- Log debug message when NPUScheduling is initialized
- Helps verify new backend is actively used during compilation

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 3: Add Logging to NPUWrapperCodegen

**Files:**
- Modify: `torch_npu/_inductor_new/codegen/wrapper.py`

- [ ] **Step 1: Add logging import and log statement**

Replace the content of `torch_npu/_inductor_new/codegen/wrapper.py` with:

```python
"""NPU-specific wrapper codegen."""

import logging
from typing import Optional

from torch._inductor import config
from torch._inductor.codegen.wrapper import (
    PythonWrapperCodegen,
    SymbolicCallArg,
    pexpr,
)
from torch._inductor.utils import cache_on_self
from torch._inductor.virtualized import V
from torch._inductor.ir import GraphPartitionSignature

logger = logging.getLogger(__name__)


class NPUWrapperCodegen(PythonWrapperCodegen):
    """
    NPU wrapper codegen that extends PythonWrapperCodegen.

    Handles NPU-specific stream conversion for triton kernel launch.
    """

    def __init__(self):
        super().__init__()
        logger.debug("NPU new backend: NPUWrapperCodegen initialized")

    @staticmethod
    def create(
        is_subgraph: bool,
        subgraph_name: str,
        parent_wrapper: PythonWrapperCodegen,
        partition_signatures: Optional[GraphPartitionSignature] = None,
    ):
        if is_subgraph:
            return super().create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures)
        return NPUWrapperCodegen()

    @cache_on_self
    def write_triton_header_once(self) -> None:
        super().write_triton_header_once()
        if config.triton.autotune_at_compile_time:
            self.kernel_autotune_calls.splice(
                "import torch_npu._inductor.runtime.triton_heuristics as triton_heuristics"
            )
        if not V.graph.cpp_wrapper:
            self.imports.splice(
                "import torch_npu._inductor.runtime.triton_heuristics as triton_heuristics"
            )

    # generate numel expr for range_tree_node
    def generate_node_numel_expr(self, kernel_name: str, node, numel_expr):
        expr = f"{kernel_name}_{node.name}_numel"
        self.writeline(f"{expr} = {pexpr(numel_expr)}")
        return SymbolicCallArg(expr, numel_expr)

    # don't assert
    def codegen_input_size_asserts(self) -> None:
        pass
```

- [ ] **Step 2: Copy to installed location**

```bash
cp /root/inductor/torch-npu-new/torch_npu/_inductor_new/codegen/wrapper.py /root/inductor/torch-npu-test-venv/lib/python3.11/site-packages/torch_npu/_inductor_new/codegen/
```

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/codegen/wrapper.py
git commit -m "feat: add logging to NPUWrapperCodegen initialization

- Log debug message when NPUWrapperCodegen is initialized
- Helps verify new backend is actively used during compilation

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 4: Export `get_backend_name` from `__init__.py`

**Files:**
- Modify: `torch_npu/_inductor_new/__init__.py`

- [ ] **Step 1: Update imports**

Edit the import statement in `torch_npu/_inductor_new/__init__.py`:

```python
from .utils import (
    patch_is_gpu,
    patch_has_triton,
    patch_has_triton_package,
    patch_tuning_process,
    patch_tuning_process_pool,
    patch_triton_key,
    patch_debug_output_code,
    get_backend_name,
)
```

- [ ] **Step 2: Copy to installed location**

```bash
cp /root/inductor/torch-npu-new/torch_npu/_inductor_new/__init__.py /root/inductor/torch-npu-test-venv/lib/python3.11/site-packages/torch_npu/_inductor_new/
```

- [ ] **Step 3: Commit**

```bash
git add torch_npu/_inductor_new/__init__.py
git commit -m "feat: export get_backend_name from __init__.py

- Make get_backend_name() available via torch_npu._inductor_new.get_backend_name()

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 5: Update Smoke Test

**Files:**
- Modify: `test_new_backend.py`

- [ ] **Step 1: Add backend verification check**

Edit `test_new_backend.py` to add backend verification after importing torch_npu._inductor:

```python
# Import torch_npu._inductor to trigger backend registration
import torch_npu._inductor

# Verify the new backend is registered
from torch_npu._inductor_new import get_backend_name
backend = get_backend_name("npu")
print(f"Registered backend: {backend}")
assert backend == "new", f"Expected 'new' backend, got '{backend}'"

# Disable debug mode to avoid assertion errors
import torch._inductor.config as config
config.debug = False
```

- [ ] **Step 2: Commit**

```bash
git add test_new_backend.py
git commit -m "test: add backend verification to smoke test

- Verify new backend is registered before running tests
- Prints backend name for visibility

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 6: Run Smoke Test and Verify

- [ ] **Step 1: Clear cache and run smoke test**

```bash
cd /tmp && source /root/inductor/torch-npu-test-venv/bin/activate && \
  rm -rf /tmp/torchinductor_root /root/.triton/dump && \
  TORCHINDUCTOR_NPU_BACKEND=new python /root/inductor/torch-npu-new/test_new_backend.py 2>&1 | grep -E "(SUCCESS|FAILURE|Registered backend|NPU device|Max absolute)"
```

Expected output:
```
Registered backend: new
NPU device: Ascend910B2
Max absolute difference: 0.0
SUCCESS: Eager and compiled outputs match!
```

- [ ] **Step 2: Verify logging works (optional)**

```bash
cd /tmp && source /root/inductor/torch-npu-test-venv/bin/activate && \
  rm -rf /tmp/torchinductor_root && \
  TORCHINDUCTOR_NPU_BACKEND=new python -c "
import logging
logging.basicConfig(level=logging.DEBUG)
import torch_npu._inductor
import torch

def fn(a):
    return (a / (torch.abs(a) + 1),)

a = torch.randn(32, 64, device='npu', dtype=torch.float32)
compiled_fn = torch.compile(fn, backend='inductor')
compiled_fn(a)
" 2>&1 | grep "NPU new backend"
```

Expected output (should see log messages):
```
DEBUG:__main__:NPU new backend: NPUScheduling initialized
DEBUG:__main__:NPU new backend: NPUWrapperCodegen initialized
```

---

## Self-Review Checklist

- [x] **Spec coverage:** All spec components are implemented:
  - `get_backend_name()` function in utils.py
  - Logging in scheduling.py and wrapper.py
  - Export from __init__.py
  - Smoke test update

- [x] **Placeholder scan:** No placeholders found. All code is complete.

- [x] **Type consistency:** Function signatures match spec exactly.

- [x] **Testing:** Smoke test verifies both backend registration and correctness.

---

## Execution

Plan complete and saved to `docs/superpowers/plans/2026-04-16-backend-verification.md`.

**Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**

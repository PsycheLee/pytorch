# Validator

A kernel-level precision validation framework for PyTorch compiled models.

## Overview

Validator is a precision testing tool designed to verify the numerical accuracy of compiled PyTorch models against eager mode reference implementations. It performs **kernel-level validation**, comparing the output of each individual kernel (e.g., Triton kernels) against reference values computed in eager mode.

This approach enables detection of subtle precision issues that may be hidden in end-to-end accuracy checks, making it particularly valuable for:

- Validating new backend implementations (NPU, GPU, etc.)
- Catching precision regressions in compiler optimizations
- Debugging numerical discrepancies in production models
- Ensuring correctness of kernel fusion and lowering passes

## Key Features

- **Kernel-Level Granularity**: Validates each fused kernel independently, isolating precision errors to specific operations
- **Input Replacement**: Re-executes kernels with clean eager reference inputs to prevent upstream error propagation
- **Multi-Backend Support**: Extensible adapter architecture for different accelerators (currently NPU Triton)
- **Minimal Intrusion**: Auto-API enables validation with just 3 lines of code
- **Detailed Reporting**: Provides per-kernel comparison metrics including absolute/relative differences and mismatch ratios
- **Forward + Backward**: Validates both forward and backward passes

## Installation

Validator is located in the PyTorch source tree at `benchmarks/validator/`. To use it:

```python
import sys
sys.path.insert(0, "path/to/pytorch")
import validator
```

## Quick Start

### Auto API (Recommended)

The auto-API provides minimal intrusion - just enable, capture, and report:

```python
import torch
import validator

# 1. Install compile-time hooks
validator.enable()

# 2. Compile your model
model = MyModel()
compiled_model = torch.compile(model, backend="inductor")

# 3. Capture kernel I/O during execution
with validator.capture():
    output = compiled_model(x)
    loss = criterion(output, target)
    loss.backward()  # Also validates backward kernels

# 4. Generate validation report
report = validator.report()

# 5. Clean up
validator.disable()
```

### Session API (Programmatic)

For more control, use the `PrecisionSession` class directly:

```python
import torch
from validator import PrecisionSession

with PrecisionSession(accelerator="npu_triton", atol=1e-5, rtol=1e-5) as session:
    model = MyModel()
    compiled_model = torch.compile(model, backend="inductor")

    # Run forward + backward
    report = session.validate(
        compiled_model, x,
        loss_fn=lambda output: criterion(output, target)
    )
```

## Architecture

### Core Components

| Module | Description |
|--------|-------------|
| `session.py` | Main orchestration - hook installation, eager execution, validation logic |
| `schema.py` | Data structures (`KernelInfo`, `CaptureRecord`, `ComparisonResult`, `ValidationReport`) |
| `auto.py` | Minimal-intrusion auto-enable API with global state management |
| `backends.py` | Backend adapter abstraction for different accelerators |
| `buffer_mapping.py` | Maps buffer names to FX nodes during graph lowering |
| `captors.py` | Runtime I/O capture abstraction for kernel invocations |
| `comparator.py` | Tensor comparison logic using `torch.allclose` |
| `report.py` | Reporter framework for validation results |

### Workflow

1. **Compile-Time Hooks**:
   - Hook `aot_module_simplified` to capture real flat args
   - Hook `GraphLowering.__init__` to track graph partitions
   - Hook `GraphLowering.run_node` to build buffer mappings
   - Hook `BackendAdapter.define_kernel` to extract kernel metadata

2. **Eager Execution**:
   - Run forward/inference graphs via `fx.Interpreter` in eager mode
   - Store all node values in `_eager_env`
   - Extract buffer values via `buffer_to_value_spec` mappings

3. **Runtime Capture**:
   - Hook `Autotuner.run()` to capture kernel I/O
   - Parse `triton_meta['signature']` to classify inputs/outputs
   - Clone tensors before/after execution

4. **Precision Comparison**:
   - Match runtime captures to compile-time `KernelInfo` schemas
   - For each kernel: replace inputs with eager refs, re-execute, compare outputs
   - Calculate absolute/relative differences, mismatch ratios

5. **Reporting**:
   - Group results by graph
   - Print detailed statistics with color coding
   - Support custom reporters

## Configuration

### Environment Variables

| Variable | Description |
|----------|-------------|
| `VALIDATOR_ENABLE` | Auto-enable on import (set to `1`) |
| `VALIDATOR_DEBUG` | Enable detailed debug output |

### API Parameters

**`PrecisionSession.__init__`**:
- `accelerator`: Backend name (`"npu_triton"`), `BackendAdapter` instance, or `None` for auto-detection
- `atol`: Absolute tolerance for `torch.allclose` (default: `1e-5`)
- `rtol`: Relative tolerance for `torch.allclose` (default: `1e-5`)
- `reporters`: List of `Reporter` instances (default: `[ConsoleReporter()]`)
- `verbose`: Enable debug output (same as `VALIDATOR_DEBUG=1`)

## Output Example

```
================================================================================
  Validator Precision Validation Report
  Accelerator: npu_triton | Time: 2026-03-16 10:30:45
================================================================================

  ── Kernel-Level Results ──
  Graph 0:
    [PASS] kernel_0_0 (triton_<...>) output[0] (torch.float32, [128, 256]):
            max_abs_diff  = 1.234567e-07
            mean_abs_diff = 4.567890e-08
            max_rel_diff  = 1.234567e-06
    [FAIL] kernel_0_1 (triton_<...>) output[0] (torch.float32, [64, 128]):
            max_abs_diff  = 1.234567e-04
            mean_abs_diff = 5.678901e-05
            max_rel_diff  = 2.345678e-03
            mismatched    = 1234/8192 (15.07%)
            WARNING: partial input replacement: buffers ['buf3'] kept runtime values (upstream error may propagate)

  ── Summary ──
  Kernel: 45 total | 42 pass | 2 fail | 0 error | 1 skip
  Tolerance: atol=1e-05, rtol=1e-05
================================================================================
```

## Extending Validator

### Adding a New Backend

Implement the `BackendAdapter` interface:

```python
from validator.backends import BackendAdapter, BACKEND_REGISTRY

class MyBackendAdapter(BackendAdapter):
    name = "my_backend"

    def is_available(self) -> bool:
        # Check if backend is available
        ...

    def install_scheduling_hook(self, patcher, session, on_define_kernel):
        # Hook into the backend's kernel definition
        ...

    def create_io_captor(self):
        # Return an IOCaptor instance for this backend
        ...

# Register the adapter
BACKEND_REGISTRY["my_backend"] = MyBackendAdapter
```

### Adding a Custom Reporter

Implement the `Reporter` interface:

```python
from validator.report import Reporter
from validator.schema import ValidationReport

class MyReporter(Reporter):
    def report(self, validation_report: ValidationReport) -> None:
        # Generate custom report
        ...
```

## Limitations

- Only supports Triton-based backends currently (extensible architecture)
- Requires eager execution of forward graphs (may be memory-intensive)
- Internal intermediate buffers from decomposed ops are skipped

## Contributing

Validator is part of the PyTorch benchmarks suite. Contributions are welcome!

## License

Same as PyTorch.

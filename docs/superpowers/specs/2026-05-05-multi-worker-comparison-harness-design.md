---
name: Multi-worker parallel execution for run_inductor_comparison.py
description: Add multi-worker parallel test execution to the NPU inductor comparison harness
type: project
---

# Multi-Worker Parallel Test Execution Design

## Overview

Add `--workers N` to `run_inductor_comparison.py` so that tests run in parallel across N NPU devices, reducing total execution time.

## Design

### Worker Isolation

Each worker process is bound to a single NPU device via `ASCEND_RT_VISIBLE_DEVICES="{device_id}"`. The harness dispatches workers to devices 0 through N-1.

### Test Distribution

The test list is split into N contiguous chunks. Worker `i` gets chunk `i` and runs on device `i`.

### Backend Execution Order

Backends run sequentially. All workers finish the current backend before moving to the next. This ensures full device isolation per test.

### Debug Artifacts

Each worker uses a per-worker debug directory (`/tmp/torch_compile_debug_worker_{id}/`) to prevent `clear_debug_dir()` from wiping other workers' artifacts. The main process collects and merges artifacts from all workers after each backend completes.

### Configuration

- `--workers N` — default `1` (preserves current single-worker behavior)
- Validated: `1 <= workers <= torch.npu.device_count()`
- At workers=1, behavior is identical to the current code path

### Data Flow

```
Main process
    ├── Collect tests (pytest --collect-only)
    ├── Split tests into N chunks
    └── For each backend:
            ├── Spawn N worker subprocesses
            │   ├── Worker 0: ASCEND_RT_VISIBLE_DEVICES=0, runs chunk 0
            │   ├── Worker 1: ASCEND_RT_VISIBLE_DEVICES=1, runs chunk 1
            │   └── ...
            └── Collect results, merge into unified dict
            └── Copy debug artifacts from per-worker dirs
    └── Generate report / cross-reference failures
```

### Implementation Scope

Single file: `test/inductor/scripts/run_inductor_comparison.py`

- Add `--workers` argument
- Add `_worker_run_tests()` function (entry point for each subprocess)
- Modify `main()` to batch-dispatch when `workers > 1`
- Add per-worker debug dir handling

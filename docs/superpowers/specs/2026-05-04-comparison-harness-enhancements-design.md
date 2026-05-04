---
name: Comparison Harness Enhancements
description: Add multiple test pattern filtering, single-backend mode, and diff-against-previous-run to the inductor comparison harness
type: project
---

# Comparison Harness Enhancements Design

## Overview

Enhance `test/inductor/scripts/run_inductor_comparison.py` to support efficient iterative debugging of specific test cases on the new inductor backend, with the ability to compare against a previous run's results.

## Why

Developers fixing regressions on the new backend need to quickly iterate on specific test cases without running the full dual-backend suite. Single-backend mode with diff-against-previous-run eliminates the need to run the old backend repeatedly.

## How to apply

All changes are additive to the existing ~483-line script. No refactoring or restructuring.

## CLI Changes

### Multiple `-k` Patterns (extending `--test`)

```bash
python run_inductor_comparison.py -k "test_conv2d" -k "test_linear"
# or
python run_inductor_comparison.py --tests "test_conv2d" "test_linear"
```

- `--test` becomes `nargs="*"` with `-k` as an alias
- Multiple patterns are combined with OR logic: `"test_conv2d or test_linear"`
- No patterns → run all tests (current default)

### Exact Test Node IDs via `--test-path`

```bash
python run_inductor_comparison.py \
  --test-path "test_torchinductor.py::TestNew::test_conv2d_basic"
```

- Multiple `--test-path` flags are combinable
- When `--test-path` is given, passes node IDs directly to pytest (bypassing `-k` filtering)
- Mutually exclusive behavior with `-k` — if both are provided, `--test-path` takes precedence

### Single-Backend Mode via `--backend`

```bash
python run_inductor_comparison.py --backend new -k "test_conv2d"
```

- `--backend {old,new}` — runs only that backend
- Skips the other backend's run loop entirely
- Produces a standalone ASCII report (pass/fail/skipped/timeout per test, no comparison columns)
- Still saves JUnit XML to `output/<backend>/results.xml`

### Diff Against Previous Run via `--compare-with`

```bash
python run_inductor_comparison.py \
  --backend new \
  --compare-with /path/to/previous_results/ \
  -k "test_conv2d"
```

- Requires `--backend` to be set
- Loads the previous run's `results.xml` from `<compare-with>/<backend>/results.xml` (auto-detect by backend flag)
- Parses JUnit XML into a result dict keyed by test name
- Merges with current results using existing status classification (OK, REGRESSION, IMPROVED, BOTH_FAILED, etc.)
- Produces a full comparison report identical to the dual-backend run format

## Implementation Approach

**Incremental additions to the existing script.** ~50-60 lines net new code across 5 areas:

| Area | Lines | Change |
|------|-------|--------|
| CLI parsing | ~10 | Add `--backend`, `--compare-with`, `--test-path`; make `--test` accept multiple args |
| Test collection | ~5 | Combine multiple `-k` patterns with OR; support `--test-path` node IDs |
| Execution flow | ~20 | Skip other backend when `--backend` set; load previous results when `--compare-with` set |
| Comparison logic | ~15 | Parse previous JUnit XML; merge with current results |
| Report generation | ~5 | Handle standalone report (no comparison) and diff-mode comparison |

## Output Format

No changes. Keep existing:
- JUnit XML per backend (`old_backend/results.xml`, `new_backend/results.xml`)
- ASCII comparison report (`comparison_report.txt`)
- Debug artifacts for failures (`failures/<test_name>/<backend>/`)

When `--compare-with` is used, the output directory contains only the current backend's results, but the comparison report reflects both runs.

## Testing

- Verify multiple `-k` patterns resolve correctly by checking collected test list
- Verify `--backend new` skips old backend run
- Verify `--compare-with` produces the same status categories as a full dual-backend run
- Run from `/tmp` using the venv Python at `/root/inductor/torch-npu-test-venv`

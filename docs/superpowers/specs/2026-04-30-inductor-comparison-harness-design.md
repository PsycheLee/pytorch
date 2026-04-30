---
name: Inductor Comparison Test Harness
description: Test harness for running, comparing, and analyzing test results of old and new inductor backends with test_torchinductor.py
type: project
---

# Inductor Comparison Test Harness Design

## Overview

A single Python script at `test/inductor/scripts/run_inductor_comparison.py` that runs `test_torchinductor.py` tests sequentially on both the old and new NPU inductor backends, collects structured results, preserves debug artifacts for failing tests, and produces an ASCII comparison report.

## Invocation

```
python test/inductor/scripts/run_inductor_comparison.py [OPTIONS]

Options:
  --test PATTERN      pytest -k pattern (default: run all tests)
  --output DIR        Output directory (default: ./comparison_results_<timestamp>/)
  --timeout SECONDS   Per-test timeout (default: 300)
```

## Execution Flow

1. **Create timestamped output directory** under `--output` path.
2. **Collect test list** — run `pytest --collect-only -q test_torchinductor.py -k <pattern>` to get the full list of test IDs.
3. **Run each backend sequentially** (old: `TORCHINDUCTOR_NPU_BACKEND=default`, new: `TORCHINDUCTOR_NPU_BACKEND=new`):
   - For each test ID:
     - Clear `torch_compile_debug/` directory.
     - Set `TORCHINDUCTOR_NPU_BACKEND` and `TORCH_COMPILE_DEBUG=1`.
     - Launch pytest as a subprocess with `start_new_session=True` for process isolation.
     - Apply per-test timeout (300s default).
     - Capture stdout/stderr to a log file.
     - Record result (passed/failed/skipped/error/timeout).
     - Copy `torch_compile_debug/run_*/torchinductor/` artifacts to a staging area: `output/<backend>/debug_staging/<test_name>/`.
4. **Cross-reference failures** — identify tests that failed on either backend.
5. **Build final failure artifacts** — for each failed test, copy both backends' debug_staging + logs into `output/failures/<test_name>/<backend>/`.
6. **Clean up staging** — remove `debug_staging/` directories.
7. **Generate comparison report** — ASCII table printed to stdout and saved to `comparison_report.txt`.

## Output Directory Structure

```
comparison_results_<timestamp>/
├── test_list.txt                    # All collected tests
├── old_backend/
│   ├── results.xml                  # JUnit XML from all tests
│   └── debug_staging/               # Per-test debug files (temp, cleaned up)
│       └── test_name/
│           └── torchinductor/...
├── new_backend/
│   ├── results.xml                  # JUnit XML from all tests
│   └── debug_staging/               # Per-test debug files (temp, cleaned up)
│       └── test_name/
│           └── torchinductor/...
├── failures/                        # Only for tests that failed on either backend
│   ├── test_name/
│   │   ├── old_backend/
│   │   │   ├── torchinductor/...
│   │   │   └── test.log
│   │   └── new_backend/
│   │       ├── torchinductor/...
│   │       └── test.log
│   └── ...
└── comparison_report.txt            # ASCII table summary
```

## Process Isolation

- Each pytest subprocess is launched with `start_new_session=True` (new process group via `os.setsid()`).
- Parent process is not affected by child signal failures or segfaults.

## Testing Protocol

- Tests run from `/tmp` directory to avoid circular dependency issues.
- Uses Python venv at `/root/inductor/torch-npu-test-venv`.

## Report Format

ASCII table with columns: test name, old result, new result, combined status.

Status categories:
- `OK` — both pass
- `REGRESSION` — old pass, new fail
- `IMPROVED` — old fail, new pass
- `BOTH_FAILED` — failed on both
- `SKIPPED_OLD` / `SKIPPED_NEW` — skipped on one backend
- `TIMEOUT_OLD` / `TIMEOUT_NEW` — timed out on one backend

Summary counts at the bottom.

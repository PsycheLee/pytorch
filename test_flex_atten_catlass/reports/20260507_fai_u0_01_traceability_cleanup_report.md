# FAI-U0 Baseline Traceability Report

Date: 2026-05-07

## Scope

FAI-U0 turns the phase-0 CATLASS FAI MVP into a reproducible and traceable baseline. It does not expand semantics yet; it keeps the supported execution shape to fp16, B=1, Hq/Hkv=8/8, S=128, D=128, no-mask, identity score_mod.

## Code Changes

- Added a structured `FAIMatchResult` in `torch_npu/_inductor/kernel/flex_attention_fai.py`.
- Kept `BACKEND="CATLASS"` and `BACKEND="CATLASS_FAI"` as explicit CATLASS requests; guard failure raises a `RuntimeError` with the exact reason.
- Added optional diagnostic output with `TORCHINDUCTOR_NPU_FLEX_ATTENTION_FAI_LOG=1`, so AUTO fallback and explicit rejection are visible in captured logs.
- Added `test_flex_atten_catlass/scripts/run_u0_baseline_verify.py` to produce correctness, guard, perf, and backend-evidence records.

## Baseline Verification

The U0 script records:

- Correctness: no-mask contiguous vs PyTorch SDPA.
- Correctness: no-mask token-major vs PyTorch SDPA.
- Guard: `D=64 + BACKEND="CATLASS"` rejects with an explicit reason.
- Perf smoke: eager SDPA vs compiled CATLASS.
- Evidence: generated wrapper `.cpp` paths, Inductor cache path, and whether the wrapper contains `FAInferFp16`, `fai_kernel.cpp`, and `fai_tiling.cpp`.

## Expected Outputs

After a container run, the script writes:

```text
test_flex_atten_catlass/results/20260507_fai_u0_baseline_results.json
test_flex_atten_catlass/results/20260507_fai_u0_baseline_results.md
test_flex_atten_catlass/artifacts/20260507_fai_u0_baseline_verify/
```

The run log should be captured under:

```text
test_flex_atten_catlass/logs/20260507_fai_u0_baseline_verify_run001.log
```

## Exit Criteria

- `BACKEND="CATLASS"` is accepted for the phase-0 shape.
- `BACKEND="CATLASS"` is rejected with a specific reason for unsupported shape.
- The generated wrapper proves this path went through CATLASS FAI and not a Python-side shortcut.
- Results, logs, reports, and selected artifacts are stored under stable test directories.

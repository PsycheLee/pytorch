# How to Run Property-Based Tests

## Prerequisites

- Python 3.8+
- pytest
- hypothesis

```bash
pip install pytest hypothesis
```

## Test Structure

All PBT tests are under `testcode/pbt/`. They use pure-Python stubs (`conftest.py`) to mock `torch_npu._C` and `torch`, so no NPU hardware is required.

```
testcode/pbt/
├── conftest.py                              # Stubs + module loading
├── test_confirmed_bugs.py                   # Fixed-input bug reproductions
├── profiler/
│   ├── test_time_conversion_pbt.py          # P1-P7 properties (9 pass, 4 fail = bugs)
│   ├── test_time_conversion_fsm.py          # FSM reference model (12 pass, 3 fail, 5 xfail)
│   └── inverse_tests/
│       └── test_time_conversion_inverse.py  # Inverse round-trip tests (4 pass, 3 fail)
├── test_enum_consistency_pbt.py             # Enum consistency PBT
├── test_enum_consistency_fsm.py             # Enum consistency FSM
└── pathmanager/
    ├── test_pathmanager_pbt.py              # PathManager PBT
    ├── test_pathmanager_fsm.py              # PathManager FSM
    └── self_consistent_tests/
        └── test_pathmanager_validation.py   # PathManager validation
```

## Run

From the repo root:

```bash
# Run all PBT tests
python3 -m pytest testcode/pbt/ -v

# Run specific test file
python3 -m pytest testcode/pbt/test_confirmed_bugs.py -v

# Run a specific test class
python3 -m pytest testcode/pbt/profiler/test_time_conversion_pbt.py -v

# Run with Hypothesis seed for reproducibility
python3 -m pytest testcode/pbt/profiler/test_time_conversion_pbt.py \
  --hypothesis-seed=12345 -v
```

Expected output for passing tests:
```
testcode/pbt/profiler/test_time_conversion_pbt.py::TestNs2UsStrRoundTrip::test_roundtrip_positive PASSED
```

Expected failures (known bugs) are marked with `@pytest.mark.xfail` and are expected to FAIL:
- `test_confirmed_bugs.py` has 5 xfail (known bugs still unfixed)
- `test_time_conversion_fsm.py` has 5 xfail (state machine sequences not yet implemented)

## Test Inventory

| Binary | Module | Properties | What it checks |
|--------|--------|------------|----------------|
| `test_confirmed_bugs.py` | `_constant.py`, `_path_manager.py`, `npu_config.py` | 18 tests (6 pass, 5 fail, 7 xpass) | Fixed-input reproductions of 5 discovered bugs |
| `test_time_conversion_pbt.py` | `_constant.py` time conversion | 7 properties (P1-P7) | Round-trip inverse: ns → us_str → ns, ns → us_float → ns, (high,low) → contact_2num → (high,low) |
| `test_time_conversion_fsm.py` | `_constant.py` time conversion | 20 tests (12 pass, 3 fail, 5 xfail) | FSM reference model matches for conversion functions |
| `test_time_conversion_inverse.py` | `_constant.py` time conversion | 7 tests (4 pass, 3 fail) | Inverse round-trip: boundary-focused |
| `test_enum_consistency_pbt.py` | `npu_config.py` _CubeMathType, `_error_code.py` ErrCode | 3 property classes | Self-consistent: unique values, round-trip, property types |
| `test_enum_consistency_fsm.py` | `_error_code.py` ErrCode | 7 tests | Degenerate FSM: enum consistency reference model |
| `test_pathmanager_*.py` | `_path_manager.py` PathManager | 3 test files | Self-consistent: path validation, traversal blocking, control char rejection |

## Reproducing a Specific Seed

The Hypothesis framework prints the seed on every failure. To replay an exact sequence:

```bash
# From the repo root
python3 -m pytest testcode/pbt/profiler/test_time_conversion_pbt.py \
  --hypothesis-seed=<seed> -v
```

## Adding New Tests

1. Create the test file under the appropriate module directory in `testcode/pbt/`
2. Use the conftest.py stubs to load target modules without NPU hardware
3. Register strategies and properties following the existing patterns
4. Run to confirm all properties pass:
   ```bash
   python3 -m pytest testcode/pbt/<path/to/test>.py -v
   ```

## Known Issues / Bugs Found

### Bug 1: convert_ns2us_str crashes on negative ns values (-1 to -99)
- **Severity:** MEDIUM
- **File:** `torch_npu/profiler/analysis/prof_common_func/_constant.py:267-279`
- **Impact:** Profiler view rendering crashes on negative timestamps in range -1 to -99
- **Details:** `bug_reports/2026-05-01-convert_ns2us_str-negative-crash.md`
- **Status:** UNFIXED

### Bug 2: convert_ns2us_float precision loss for values > ~9×10¹⁵
- **Severity:** LOW
- **File:** `torch_npu/profiler/analysis/prof_common_func/_constant.py:257-265`
- **Impact:** 1ns precision loss at extreme values (104+ days of nanoseconds)
- **Details:** `bug_reports/2026-05-01-convert_ns2us_float-precision-loss.md`
- **Status:** UNFIXED

### PathManager path traversal + control char injection
- **Severity:** HIGH (originally)
- **Files:** `torch_npu/utils/_path_manager.py:157-187`
- **Status:** **FIXED** — Code now has explicit `".."` traversal check and `ord(c) < 32` control character rejection. Verified by XPASS in confirmed bug tests.

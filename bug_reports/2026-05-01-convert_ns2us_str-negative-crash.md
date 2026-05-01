## Bug: convert_ns2us_str crashes on negative ns values (-1 to -99)

**Severity:** MEDIUM
**Type:** Logic
**File:** torch_npu/profiler/analysis/prof_common_func/_constant.py:267-279
**Function:** convert_ns2us_str()

### Root Cause

At line 274, `ns` is converted to string via `str(ns)`, then the code checks `len(ns) <= 3`. For negative ns values -1 to -99, `str(ns)` has length 2-3 (e.g., `"-1"` is 2 chars). The code enters the `len(ns) <= 3` branch and produces `"0." + (3 - len(ns)) * "0" + ns`, which embeds the minus sign inside the decimal part: `-1 → "0.0-1"`, `-10 → "0.-10"`. The resulting string is not a valid decimal number, so `convert_us2ns()` crashes with `ValueError: invalid literal for int() with base 10`.

The bug only affects the range `-1` to `-99` (inclusive). Values with `|ns| >= 100` have `len(str(ns)) >= 4` and enter the correct `ns[:-3] + "." + ns[-3:]` branch, which handles the minus sign correctly.

### Impact

MEDIUM — Profiler modules that call `convert_ns2us_str` on potentially negative values (e.g., `_memory_prepare_parser.py`, `_kernel_view_parser.py`) will crash if given negative ns values in the range -1 to -99. This can cause:
- Memory view rendering failure if a timestamp difference is negative
- Kernel timeline display failure
- Any profiler output that processes negative timestamps or corrupted data

All callers pass profiler timestamps which are normally non-negative, but timestamp differences or corrupted data could be negative.

### Minimal Reproduction

```python
# Any of these produce non-parseable strings:
convert_ns2us_str(-1)    # → "0.0-1"  → ValueError
convert_ns2us_str(-10)   # → "0.-10"  → ValueError
convert_ns2us_str(-99)   # → "0.-99"  → ValueError
```

### Expected vs Actual

| Input | Expected (us string) | Actual | convert_us2ns(actual) |
|-------|---------------------|--------|----------------------|
| -1 | "-0.001" | "0.0-1" | ValueError |
| -10 | "-0.010" | "0.-10" | ValueError |
| -99 | "-0.099" | "0.-99" | ValueError |
| -100 | "-0.100" | "-0.100" | -100 (correct) |
| -999 | "-0.999" | "-0.999" | -999 (correct) |

### Fix

The string construction must handle the leading minus sign before formatting the decimal part:

```diff
 def convert_ns2us_str(ns, tail="") -> str:
     if abs(ns) == float("inf"):
         return str(ns)
     if not isinstance(ns, int):
         raise RuntimeError("Input must be integer." + prof_error(ErrCode.TYPE))
+    sign = ""
+    if ns < 0:
+        sign = "-"
+        ns = -ns
     ns = str(ns)
     if len(ns) <= 3:
-        result = "0." + (3 - len(ns)) * "0" + ns
+        result = sign + "0." + (3 - len(ns)) * "0" + ns
     else:
-        result = ns[:-3] + "." + ns[-3:]
+        result = sign + ns[:-3] + "." + ns[-3:]
     return result + tail
```

### Confirmed By
TestBug1ConvertNs2UsStrNegative.test_ns_negative_one
TestBug1ConvertNs2UsStrNegative.test_ns_negative_ten
TestBug1ConvertNs2UsStrNegative.test_ns_negative_99

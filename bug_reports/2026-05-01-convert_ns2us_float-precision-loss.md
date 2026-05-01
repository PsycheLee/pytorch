## Bug: convert_ns2us_float loses 1ns precision for values > ~9×10¹⁵

**Severity:** LOW
**Type:** Logic
**File:** torch_npu/profiler/analysis/prof_common_func/_constant.py:257-265
**Function:** convert_ns2us_float()

### Root Cause

At line 263, `ns / Constant.NS_TO_US` performs float64 division. The float64 type has a 53-bit mantissa (~15-16 decimal digits of precision). For integer ns values > 2⁵³ × 1000 ≈ 9 × 10¹⁵, `ns / 1000.0` cannot be exactly represented. The division rounds to the nearest float64, losing 1ns of precision when converting back via `round(us * 1000)`.

The threshold is approximately `9.007 × 10¹⁵` (2⁵³ × 1000). At ns = 8,801,592,865,923,397, the result is off by 1ns.

### Impact

LOW — The profiler would need to run continuously for ~104 days of nanoseconds to hit the precision threshold. Real profiling sessions are hours or minutes. However, any operation that sums or multiplies timestamps could cross this threshold earlier. The string version (`convert_ns2us_str`) is exact for all values and should be preferred for high-precision output.

### Minimal Reproduction

```python
convert_ns2us_float(8801592865923397)
# = 8801592865923.396
# round(8801592865923.396 * 1000) = 8801592865923396
# Expected: 8801592865923397  (off by 1ns)
```

Any non-power-of-10 value near or above 9×10¹⁵ triggers this.

### Expected vs Actual

| Input (ns) | Expected (us) | Actual (us) | round(us×1000) | Match |
|-----------|---------------|-------------|----------------|-------|
| 8801592865923397 | 8801592865923.397 | 8801592865923.396 | 8801592865923396 | No (off by 1) |
| 9000000000000000 | 9000000000000.0 | 9000000000000.0 | 9000000000000000 | Yes (exact power) |
| 12345678901234567 | 12345678901234.567 | 12345678901234.566 | 12345678901234566 | No (off by 1) |

### Fix

Use integer arithmetic when exact precision matters, or document the float precision limitation. The string version (`convert_ns2us_str`) is already exact for all inputs.

```diff
 def convert_ns2us_float(ns) -> float:
     if abs(ns) == float("inf"):
         return ns
     if not isinstance(ns, int):
         raise RuntimeError("Input must be integer." + prof_error(ErrCode.TYPE))
+    # NOTE: float64 has ~15-16 decimal digits of precision.
+    # For ns > 9e15, this loses 1ns precision. Use convert_ns2us_str for exact output.
     us = float(ns / Constant.NS_TO_US)
     return us
```

Alternatively, for exact float conversion:
```python
# Replace with integer division to avoid float precision loss:
us = ns / Constant.NS_TO_US  # Python 3 division returns float
# Use Decimal for full precision:
from decimal import Decimal
us = float(Decimal(ns) / Decimal(Constant.NS_TO_US))
```

### Confirmed By
TestBug2ConvertNs2UsFloatPrecision.test_large_ns_precision

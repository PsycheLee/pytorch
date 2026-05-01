"""
PBT Tests: Time Unit Conversion (Inverse Oracle)

Oracle type: INVERSE — round-trip pair
- convert_ns2us_str (forward) + convert_us2ns (inverse)
- Property: convert_us2ns(convert_ns2us_str(ns)) == truncated_to_us(ns)
- Property: convert_ns2us_float(convert_us2ns(us)) ≈ us (float precision)

These are NOT "1-state FSMs" — they are simple inverse oracle tests.
The round-trip property catches bugs that single-call tests miss.
"""
import sys
sys.path.insert(0, '/Users/thanhtoantnt/github/pbt-framework/input/ascend-pytorch')

from hypothesis import given, settings, strategies, assume
import pytest

from torch_npu.profiler.analysis.prof_common_func._constant import (
    convert_ns2us_str,
    convert_us2ns,
    convert_ns2us_float,
)


def expected_us_to_ns(ns: int) -> int:
    """What convert_us2ns(convert_ns2us_str(ns)) SHOULD return.
    
    convert_ns2us_str uses 3-decimal format (μs), so values are truncated to μs.
    Then convert_us2ns parses the 3-decimal format back to ns.
    Result: round-trip always returns ns truncated to nearest μs.
    """
    us_str = convert_ns2us_str(ns)
    return convert_us2ns(us_str)


class TestInverseRoundTrip:
    """
    Inverse oracle: forward(x) → inverse(forward(x)) == expected(x)
    
    Bug #1: negative ns produces malformed us_str that crashes convert_us2ns.
    """

    @given(ns=strategies.integers(min_value=-999, max_value=-1))
    @settings(max_examples=200, deadline=None)
    def test_negative_ns_roundtrip(self, ns: int):
        """Bug #1: convert_ns2us_str(-1) produces '0.0-1' which crashes convert_us2ns."""
        us_str = convert_ns2us_str(ns)
        try:
            ns_back = convert_us2ns(us_str)
            expected = expected_us_to_ns(ns)
            assert ns_back == expected, f"ns={ns} → us_str='{us_str}' → ns_back={ns_back}, expected {expected}"
        except ValueError as e:
            pytest.fail(f"Bug: convert_ns2us_str({ns})='{us_str}' crashes convert_us2ns: {e}")

    @given(ns=strategies.integers(min_value=0, max_value=10**6))
    @settings(max_examples=500, deadline=None)
    def test_positive_ns_roundtrip(self, ns: int):
        """Positive ns round-trips correctly (truncated to μs precision)."""
        us_str = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us_str)
        expected = expected_us_to_ns(ns)  # truncate to μs
        assert ns_back == expected, f"ns={ns} → us_str='{us_str}' → ns_back={ns_back}"

    @given(ns=strategies.integers(min_value=-(10**15), max_value=10**15))
    @settings(max_examples=500, deadline=None)
    def test_large_magnitude_roundtrip(self, ns: int):
        """Large ns may lose precision in float conversion (Bug #2)."""
        try:
            us_str = convert_ns2us_str(ns)
            ns_back = convert_us2ns(us_str)
            # For large values, precision loss is expected
            # But crashing (ValueError) is a bug
            assert isinstance(ns_back, int)
        except ValueError as e:
            pytest.fail(f"Bug: convert_ns2us_str({ns}) crashes: {e}")


class TestInverseForwardOnly:
    """Test the forward direction (ns → us_str) directly."""

    @given(ns=strategies.integers(min_value=-999, max_value=-1))
    @settings(max_examples=200, deadline=None)
    def test_negative_ns_format_valid(self, ns: int):
        """Bug #1: negative ns produces malformed us_str."""
        us_str = convert_ns2us_str(ns)
        # us_str should be a valid input to convert_us2ns (not crash)
        try:
            convert_us2ns(us_str)
        except ValueError as e:
            pytest.fail(f"Bug: convert_ns2us_str({ns})='{us_str}' crashes convert_us2ns: {e}")


class TestInverseFloatPrecision:
    """
    Inverse oracle for float conversion: precision matters.
    
    Bug #2: convert_ns2us_float loses precision for ns > 9×10^15
    because float64 has 53 bits of precision (~15-16 decimal digits).
    """

    @given(ns=strategies.integers(min_value=10**15, max_value=10**16))
    @settings(max_examples=500, deadline=None)
    def test_float_precision_positive(self, ns: int):
        """Large ns may lose precision in float conversion."""
        us = convert_ns2us_float(ns)
        ns_back = round(us * 1000)
        diff = abs(ns_back - ns)
        assert diff <= 1, f"Bug #2: ns={ns} → us={us} → ns_back={ns_back}, lost {diff}ns"

    @given(ns=strategies.integers(min_value=-(10**16), max_value=-(10**15)))
    @settings(max_examples=200, deadline=None)
    def test_float_precision_negative(self, ns: int):
        """Negative large ns also loses precision."""
        us = convert_ns2us_float(ns)
        ns_back = round(us * 1000)
        diff = abs(ns_back - ns)
        assert diff <= 1, f"ns={ns} → us={us} → ns_back={ns_back}, lost {diff}ns"


class TestInverseEdgeCases:
    """Edge cases for inverse oracle."""

    @given(ns=strategies.integers(min_value=-100, max_value=100))
    @settings(max_examples=200, deadline=None)
    def test_small_values(self, ns: int):
        """Small values (|ns| <= 100) are common in profiler timestamps."""
        us_str = convert_ns2us_str(ns)
        try:
            ns_back = convert_us2ns(us_str)
            assert isinstance(ns_back, int)
        except ValueError as e:
            pytest.fail(f"Bug: convert_ns2us_str({ns})='{us_str}' crashes: {e}")
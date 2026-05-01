"""
PBT tests for torch_npu profiler time conversion functions.

Bug Family: Time-Unit-Conversion-Roundtrip [HIGH]
Oracle type: INVERSE (round-trip)
Functions tested:
  - convert_ns2us_str / convert_us2ns
  - convert_ns2us_float
  - contact_2num

Properties:
  P1: ns → us_str → ns round-trip (INVERSE)
  P2: ns → us_float → ns round-trip (INVERSE, with rounding tolerance)
  P3: (high, low) → contact_2num → (high', low') round-trip (INVERSE)
  P4: convert_ns2us_str output is always a valid decimal string
  P5: contact_2num commutativity with zero
  P6: convert_ns2us_str never crashes on valid integer input (CRASH-ONLY)
"""
import sys
import pytest
from hypothesis import given, settings, assume, example, Verbosity
from hypothesis import strategies as st

# Import from conftest-loaded modules
_constant = sys.modules["torch_npu.profiler.analysis.prof_common_func._constant"]

convert_ns2us_str = _constant.convert_ns2us_str
convert_us2ns = _constant.convert_us2ns
convert_ns2us_float = _constant.convert_ns2us_float
contact_2num = _constant.contact_2num


# ─── Strategies ───

# Positive nanoseconds: profiler timestamps are typically positive
st_ns_positive = st.integers(min_value=0, max_value=10**18)

# All integers (including negative): found Bug #1 with negative values
st_ns_all = st.integers(min_value=-(10**18), max_value=10**18)

# Small integers: where the negative-number bug lives (|ns| <= 999)
st_ns_small = st.integers(min_value=-999, max_value=999)

# Boundary integers
st_ns_boundary = st.one_of(
    st.just(0), st.just(1), st.just(-1),
    st.just(999), st.just(-999),
    st.just(1000), st.just(-1000),
    st.just(1001), st.just(-1001),
    st.just(999999), st.just(-999999),
    st.just(1000000), st.just(-1000000),
)

# For contact_2num: unsigned 32-bit values (positive)
st_high = st.integers(min_value=0, max_value=(1 << 32) - 1)
st_low = st.integers(min_value=0, max_value=(1 << 32) - 1)

# For contact_2num: including negative high (sign bit)
st_high_signed = st.integers(min_value=-(1 << 31), max_value=(1 << 31) - 1)
st_low_signed = st.integers(min_value=0, max_value=(1 << 32) - 1)


# ─── P1: ns → us_str → ns round-trip ───

class TestNs2UsStrRoundTrip:
    """INVERSE oracle: convert_ns2us_str and convert_us2ns must round-trip."""

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_roundtrip_positive(self, ns):
        """Positive ns values must round-trip through string conversion."""
        us_str = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us_str)
        assert ns_back == ns, f"ns={ns} → us_str='{us_str}' → ns_back={ns_back}"

    @given(ns=st_ns_all)
    @settings(max_examples=200, deadline=None)
    def test_roundtrip_all_integers(self, ns):
        """All integer ns values (including negative) must round-trip.
        
        BUG: This FAILS for negative ns with |ns| <= 999.
        convert_ns2us_str(-1) → '0.0-1' → ValueError in convert_us2ns.
        convert_ns2us_str(-999) → '0.-999' → ValueError in convert_us2ns.
        """
        us_str = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us_str)
        assert ns_back == ns, f"ns={ns} → us_str='{us_str}' → ns_back={ns_back}"

    @given(ns=st_ns_small)
    @settings(max_examples=200, deadline=None)
    def test_roundtrip_small_integers(self, ns):
        """Focus on the range where the negative-number bug lives: |ns| <= 999."""
        us_str = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us_str)
        assert ns_back == ns, f"ns={ns} → us_str='{us_str}' → ns_back={ns_back}"

    @given(ns=st_ns_boundary)
    @settings(max_examples=50, deadline=None)
    @example(ns=0)
    @example(ns=-1)
    @example(ns=-999)
    @example(ns=-1000)
    @example(ns=-1001)
    def test_roundtrip_boundary(self, ns):
        """Boundary values: 0, ±1, ±999, ±1000, ±1001, etc."""
        us_str = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us_str)
        assert ns_back == ns, f"ns={ns} → us_str='{us_str}' → ns_back={ns_back}"


# ─── P2: ns → us_float → ns round-trip ───

class TestNs2UsFloatRoundTrip:
    """INVERSE oracle: convert_ns2us_float must round-trip with rounding."""

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_float_roundtrip_positive(self, ns):
        """Positive ns must round-trip through float conversion."""
        us = convert_ns2us_float(ns)
        ns_back = round(us * 1000)
        assert ns_back == ns, f"ns={ns} → us={us} → ns_back={ns_back}"

    @given(ns=st_ns_all)
    @settings(max_examples=200, deadline=None)
    def test_float_roundtrip_all(self, ns):
        """All integer ns must round-trip through float conversion.
        
        Note: float division may lose precision for very large ns values.
        """
        us = convert_ns2us_float(ns)
        ns_back = round(us * 1000)
        assert ns_back == ns, f"ns={ns} → us={us} → ns_back={ns_back}"


# ─── P3: (high, low) → contact_2num → (high', low') round-trip ───

class TestContact2NumRoundTrip:
    """INVERSE oracle: contact_2num must round-trip with bit extraction."""

    @given(high=st_high, low=st_low)
    @settings(max_examples=200, deadline=None)
    def test_roundtrip_unsigned(self, high, low):
        """Unsigned (high, low) must round-trip through contact_2num."""
        combined = contact_2num(high, low)
        high_back = combined >> 32
        low_back = combined & ((1 << 32) - 1)
        assert high_back == high, f"high={high}, low={low}: high_back={high_back}"
        assert low_back == low, f"high={high}, low={low}: low_back={low_back}"

    @given(high=st_high, low=st_low)
    @settings(max_examples=200, deadline=None)
    @example(high=0, low=0)
    @example(high=1, low=0)
    @example(high=0, low=1)
    @example(high=0xFFFFFFFF, low=0xFFFFFFFF)
    def test_combined_value_properties(self, high, low):
        """contact_2num result should equal high << 32 | low for unsigned values."""
        combined = contact_2num(high, low)
        expected = (high << 32) | low
        assert combined == expected, f"combined={combined}, expected={expected}"


# ─── P4: convert_ns2us_str output format ───

    @given(high=st_high_signed, low=st_low_signed)
    @settings(max_examples=200, deadline=None)
    def test_roundtrip_signed(self, high, low):
        """Signed high_num must round-trip through contact_2num.

        Python handles negative high_num correctly via arithmetic right shift.
        """
        combined = contact_2num(high, low)
        high_back = combined >> 32
        low_back = combined & ((1 << 32) - 1)
        assert high_back == high, f"high={high}, low={low}: high_back={high_back}"
        assert low_back == low, f"high={high}, low={low}: low_back={low_back}"


# ─── P4: convert_ns2us_str output format ───

class TestNs2UsStrFormat:
    """Output structure invariant: convert_ns2us_str must produce valid decimal."""

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_output_is_valid_decimal_string(self, ns):
        """Output must be a string matching N.NNN format (for positive ns)."""
        result = convert_ns2us_str(ns)
        # Should be parseable by convert_us2ns without crash
        ns_back = convert_us2ns(result)
        assert isinstance(ns_back, int)


# ─── P6: Never crashes on valid integer input ───

class TestNeverCrashes:
    """CRASH-ONLY floor: these functions must not raise unexpected exceptions."""

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_convert_ns2us_str_no_crash(self, ns):
        """convert_ns2us_str must not raise on positive integer input."""
        result = convert_ns2us_str(ns)
        assert isinstance(result, str)

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_convert_ns2us_float_no_crash(self, ns):
        """convert_ns2us_float must not raise on positive integer input."""
        result = convert_ns2us_float(ns)
        assert isinstance(result, float)

    @given(high=st.integers(min_value=0, max_value=2**63), low=st.integers(min_value=0, max_value=2**32))
    @settings(max_examples=200, deadline=None)
    def test_contact_2num_no_crash(self, high, low):
        """contact_2num must not raise on any integer input."""
        result = contact_2num(high, low)
        assert isinstance(result, int)

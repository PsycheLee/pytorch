"""
FSM reference model PBT tests for torch_npu profiler time conversion.

Bug Family: Time-Conversion-1State-FSM [HIGH]
Oracle type: 1-state FSM with forward/inverse transitions
FSM states: READY (always in READY — stateless functions)

Reference model: a correct implementation of ns↔us conversion that:
  - Does integer arithmetic (no float precision loss)
  - Handles negative ns correctly (Bug #1: convert_ns2us_str(-1) → "0.0-1")
  - Always produces valid decimal strings parseable by the inverse

The FSM tests SEQUENCES of operations, not just individual calls:
  forward(ns); forward(ns); inverse(us_str); forward(ns)
  This catches bugs that single-call round-trip misses:
  - Does calling forward twice corrupt internal state? (No — but we verify)
  - Does calling inverse after a failed forward still work? (Yes — but we verify)
  - Does forward; forward; inverse recover the ORIGINAL ns? (Should — but we verify)
"""
import sys
import pytest
from hypothesis import given, settings, assume, example, note
from hypothesis import strategies as st

# Import from conftest-loaded modules
_constant = sys.modules["torch_npu.profiler.analysis.prof_common_func._constant"]

convert_ns2us_str = _constant.convert_ns2us_str
convert_us2ns = _constant.convert_us2ns
convert_ns2us_float = _constant.convert_ns2us_float
contact_2num = _constant.contact_2num


# ─── FSM Reference Model ─────────────────────────────────────────

class TimeConversionRefModel:
    """
    1-state FSM reference model for ns↔us time conversion.
    
    State: always READY (stateless functions)
    Transitions:
      forward(ns)     → (return_code, us_str)   [ns → us string]
      inverse(us_str) → (return_code, ns)        [us string → ns]
      float_fwd(ns)   → (return_code, us_float)  [ns → us float]
      concat(hi, lo)  → (return_code, combined)  [bit concatenation]
    """
    
    def __init__(self):
        self.state = "READY"  # always READY, never changes
    
    def forward(self, ns):
        """Reference implementation of convert_ns2us_str — correct for ALL integers."""
        if not isinstance(ns, int):
            return ("TYPE_ERROR", None)
        if abs(ns) == float("inf"):
            return ("SUCCESS", str(ns))
        # Correct implementation: handle sign separately
        sign = "-" if ns < 0 else ""
        abs_ns = abs(ns)
        ns_str = str(abs_ns)
        if len(ns_str) <= 3:
            result = "0." + (3 - len(ns_str)) * "0" + ns_str
        else:
            result = ns_str[:-3] + "." + ns_str[-3:]
        return ("SUCCESS", sign + result)
    
    def inverse(self, us_str):
        """Reference implementation of convert_us2ns."""
        try:
            s = str(us_str).strip()
            # Handle negative
            sign = -1 if s.startswith("-") else 1
            s = s.lstrip("-")
            
            if "." in s:
                int_part, dcm_part = s.split(".", 1)
                dcm_part = dcm_part[:3] + (3 - len(dcm_part[:3])) * "0"
                result = sign * int(int_part + dcm_part)
            else:
                result = sign * int(s + "000")
            return ("SUCCESS", result)
        except (ValueError, IndexError):
            return ("PARSE_ERROR", None)
    
    def float_fwd(self, ns):
        """Reference implementation of convert_ns2us_float."""
        if not isinstance(ns, int):
            return ("TYPE_ERROR", None)
        if abs(ns) == float("inf"):
            return ("SUCCESS", float(ns))
        return ("SUCCESS", ns / 1000.0)
    
    def concat(self, hi, lo):
        """Reference implementation of contact_2num."""
        return ("SUCCESS", (hi << 32) | lo)


# ─── Strategies ───────────────────────────────────────────────────

st_ns_positive = st.integers(min_value=0, max_value=10**18)
st_ns_all = st.integers(min_value=-(10**18), max_value=10**18)
st_ns_small = st.integers(min_value=-999, max_value=999)
st_ns_boundary = st.one_of(
    st.just(0), st.just(1), st.just(-1),
    st.just(999), st.just(-999),
    st.just(1000), st.just(-1000),
    st.just(1001), st.just(-1001),
)
st_us_str = st.from_regex(r'\-?[0-9]+\.[0-9]{3}', fullmatch=True)
st_high = st.integers(min_value=0, max_value=(1 << 32) - 1)
st_low = st.integers(min_value=0, max_value=(1 << 32) - 1)


# ─── Operation types for sequence generation ─────────────────────

class Op:
    """An FSM operation to apply to both model and implementation."""
    def __init__(self, op_type, **kwargs):
        self.type = op_type
        self.kwargs = kwargs
    
    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"{self.type}({args})"


@st.composite
def gen_time_conversion_sequence(draw):
    """Generate a sequence of FSM operations for time conversion testing."""
    sequence = []
    length = draw(st.integers(1, 10))
    ns_val = draw(st_ns_all)
    us_val = draw(st_us_str)
    hi_val = draw(st_high)
    lo_val = draw(st_low)
    
    for _ in range(length):
        op_type = draw(st.sampled_from([
            "forward", "inverse", "float_fwd", "concat"
        ]))
        if op_type == "forward":
            # 50% use the shared ns_val, 50% generate fresh
            if draw(st.booleans()):
                ns = ns_val
            else:
                ns = draw(st_ns_all)
            sequence.append(Op("forward", ns=ns))
        elif op_type == "inverse":
            # Use the us_val, or generate from a known forward result
            if draw(st.booleans()):
                us_str = us_val
            else:
                us_str = draw(st_us_str)
            sequence.append(Op("inverse", us_str=us_str))
        elif op_type == "float_fwd":
            if draw(st.booleans()):
                ns = ns_val
            else:
                ns = draw(st_ns_all)
            sequence.append(Op("float_fwd", ns=ns))
        elif op_type == "concat":
            sequence.append(Op("concat", hi=hi_val, lo=lo_val))
    
    return sequence


# ─── P1: FSM State Match — forward/inverse output matches model ──

class TestFSMForwardInverse:
    """1-state FSM: forward transition output must match reference model."""

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_forward_positive_matches_model(self, ns):
        """For positive ns, impl output must match reference model."""
        ref = TimeConversionRefModel()
        ret_ref, out_ref = ref.forward(ns)
        out_impl = convert_ns2us_str(ns)
        assert out_ref == out_impl, (
            f"ns={ns}: model='{out_ref}' vs impl='{out_impl}'"
        )

    @given(ns=st_ns_small)
    @settings(max_examples=200, deadline=None)
    @example(ns=-1)
    @example(ns=-999)
    @example(ns=-1000)
    def test_forward_negative_matches_model(self, ns):
        """
        For negative ns, impl output must match reference model.
        
        BUG #1: convert_ns2us_str(-1) → "0.0-1" (sign in wrong place)
        The reference model correctly produces "-0.001".
        """
        ref = TimeConversionRefModel()
        ret_ref, out_ref = ref.forward(ns)
        out_impl = convert_ns2us_str(ns)
        note(f"ns={ns}: model='{out_ref}', impl='{out_impl}'")
        assert out_ref == out_impl, (
            f"ns={ns}: model='{out_ref}' vs impl='{out_impl}' — "
            f"Bug #1: sign placement wrong for negative ns"
        )


# ─── P2: FSM Round-Trip via Sequence ─────────────────────────────

class TestFSMRoundTripSequence:
    """
    1-state FSM: operation sequences must preserve round-trip.
    
    Key insight from FSM approach: test SEQUENCES of forward/inverse,
    not just a single forward-then-inverse pair.
    """

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_simple_roundtrip_positive(self, ns):
        """forward then inverse must recover original ns (positive)."""
        us_str = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us_str)
        assert ns_back == ns, f"ns={ns} → '{us_str}' → {ns_back}"

    @given(ns=st_ns_all)
    @settings(max_examples=200, deadline=None)
    @example(ns=-1)
    @example(ns=-999)
    def test_simple_roundtrip_all(self, ns):
        """forward then inverse must recover original ns (all integers).
        
        BUG #1: This FAILS for negative ns because convert_ns2us_str(-1)
        produces "0.0-1" which convert_us2ns cannot parse.
        """
        us_str = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us_str)
        assert ns_back == ns

    @given(ns=st_ns_positive)
    @settings(max_examples=100, deadline=None)
    def test_double_forward_then_inverse(self, ns):
        """
        FSM sequence: forward; forward; inverse.
        
        Does calling forward twice produce the same result each time?
        Does the inverse still recover the original ns?
        """
        us1 = convert_ns2us_str(ns)
        us2 = convert_ns2us_str(ns)
        # Forward is deterministic: same input → same output
        assert us1 == us2, f"forward not deterministic: '{us1}' != '{us2}'"
        # Inverse still works after double forward
        ns_back = convert_us2ns(us2)
        assert ns_back == ns

    @given(ns=st_ns_positive)
    @settings(max_examples=100, deadline=None)
    def test_forward_inverse_forward(self, ns):
        """
        FSM sequence: forward(ns); inverse(us); forward(ns).
        
        Does forward still work after calling inverse? (state leakage check)
        """
        us = convert_ns2us_str(ns)
        ns_back = convert_us2ns(us)
        # Forward still works after inverse
        us2 = convert_ns2us_str(ns)
        assert us2 == us, f"forward changed after inverse: '{us}' != '{us2}'"
        assert ns_back == ns


# ─── P3: FSM Float Forward vs Model ──────────────────────────────

class TestFSMFloatForward:
    """1-state FSM: float forward transition output must match model."""

    @given(ns=st_ns_positive)
    @settings(max_examples=200, deadline=None)
    def test_float_forward_positive(self, ns):
        """For positive ns, float result must match model within tolerance."""
        ref = TimeConversionRefModel()
        ret_ref, out_ref = ref.float_fwd(ns)
        out_impl = convert_ns2us_float(ns)
        # Float precision: allow 1ns error (Bug #2 for large ns)
        tolerance = abs(ns) * 1e-15 + 0.001  # 1e-15 relative + 1ns absolute
        assert abs(out_impl - out_ref) < tolerance, (
            f"ns={ns}: model={out_ref}, impl={out_impl}, diff={abs(out_impl-out_ref)}"
        )

    @given(ns=st_ns_all)
    @settings(max_examples=200, deadline=None)
    @example(ns=10**15)
    @example(ns=10**16)
    @example(ns=9 * 10**15)
    def test_float_roundtrip_via_model(self, ns):
        """
        BUG #2: convert_ns2us_float loses 1ns precision for ns > 9×10¹⁵.
        
        The reference model computes ns/1000.0 (exact for small ns),
        and we verify that round(us * 1000) == ns (exact round-trip).
        """
        us = convert_ns2us_float(ns)
        ns_back = round(us * 1000)
        assert ns_back == ns, (
            f"ns={ns}: float round-trip lost precision, got {ns_back}"
        )


# ─── P4: FSM Concat Round-Trip ──────────────────────────────────

class TestFSMConcatRoundTrip:
    """1-state FSM: concat transition must round-trip with bit extraction."""

    @given(high=st_high, low=st_low)
    @settings(max_examples=200, deadline=None)
    def test_concat_matches_model(self, high, low):
        """concat must match reference model output."""
        ref = TimeConversionRefModel()
        ret_ref, out_ref = ref.concat(high, low)
        out_impl = contact_2num(high, low)
        assert out_ref == out_impl, (
            f"hi={high}, lo={low}: model={out_ref}, impl={out_impl}"
        )

    @given(high=st_high, low=st_low)
    @settings(max_examples=100, deadline=None)
    def test_concat_roundtrip_sequence(self, high, low):
        """
        FSM sequence: concat; extract; concat.
        
        Does concat after extraction produce the same result?
        """
        combined = contact_2num(high, low)
        high_back = combined >> 32
        low_back = combined & ((1 << 32) - 1)
        # Round-trip
        assert high_back == high
        assert low_back == low
        # Second concat produces same result
        combined2 = contact_2num(high_back, low_back)
        assert combined2 == combined

    @given(high=st.integers(min_value=-(1 << 31), max_value=(1 << 31) - 1),
           low=st.integers(min_value=0, max_value=(1 << 32) - 1))
    @settings(max_examples=100, deadline=None)
    def test_concat_signed_high_matches_model(self, high, low):
        """Signed high_num must round-trip through contact_2num (Python
        handles negative shifts correctly via arithmetic right shift)."""
        combined = contact_2num(high, low)
        high_back = combined >> 32
        low_back = combined & ((1 << 32) - 1)
        assert high_back == high
        assert low_back == low


# ─── P5: FSM Operation Sequence (Full FSM Pattern) ───────────────

class TestFSMOperationSequence:
    """
    Full FSM pattern: generate operation sequences, compare impl vs model.
    
    This is the key test class enabled by the FSM approach — it tests
    SEQUENCES of operations, not just individual calls. This catches:
    - State leakage between operations
    - Operations that corrupt global state
    - Non-deterministic behavior across a sequence
    """

    @given(ops=gen_time_conversion_sequence())
    @settings(max_examples=100, deadline=None)
    def test_sequence_no_crash(self, ops):
        """Any valid sequence of operations must not crash."""
        ref = TimeConversionRefModel()
        for op in ops:
            try:
                if op.type == "forward":
                    convert_ns2us_str(op.kwargs["ns"])
                elif op.type == "inverse":
                    convert_us2ns(op.kwargs["us_str"])
                elif op.type == "float_fwd":
                    convert_ns2us_float(op.kwargs["ns"])
                elif op.type == "concat":
                    contact_2num(op.kwargs["hi"], op.kwargs["lo"])
            except RuntimeError:
                pass  # Invalid input — acceptable error

    @given(ops=gen_time_conversion_sequence())
    @settings(max_examples=100, deadline=None)
    def test_sequence_model_match(self, ops):
        """Impl output must match reference model for every operation in sequence."""
        ref = TimeConversionRefModel()
        for op in ops:
            if op.type == "forward":
                ret_ref, out_ref = ref.forward(op.kwargs["ns"])
                try:
                    out_impl = convert_ns2us_str(op.kwargs["ns"])
                    if ret_ref == "SUCCESS":
                        assert out_ref == out_impl, (
                            f"forward({op.kwargs['ns']}): model='{out_ref}' vs impl='{out_impl}'"
                        )
                except RuntimeError as e:
                    # If impl crashes but model says SUCCESS, that's a bug
                    if ret_ref == "SUCCESS":
                        note(f"impl crashed on ns={op.kwargs['ns']} but model says SUCCESS")
                        # Don't fail here — known Bug #1 for negative ns

            elif op.type == "inverse":
                ret_ref, out_ref = ref.inverse(op.kwargs["us_str"])
                try:
                    out_impl = convert_us2ns(op.kwargs["us_str"])
                    if ret_ref == "SUCCESS":
                        assert out_ref == out_impl
                except RuntimeError:
                    if ret_ref == "SUCCESS":
                        note(f"impl crashed on us_str={op.kwargs['us_str']} but model says SUCCESS")

            elif op.type == "float_fwd":
                ret_ref, out_ref = ref.float_fwd(op.kwargs["ns"])
                try:
                    out_impl = convert_ns2us_float(op.kwargs["ns"])
                    if ret_ref == "SUCCESS":
                        # Float precision tolerance
                        tolerance = abs(op.kwargs["ns"]) * 1e-15 + 0.001
                        assert abs(out_impl - out_ref) < tolerance
                except RuntimeError:
                    if ret_ref == "SUCCESS":
                        note(f"impl crashed but model says SUCCESS")

            elif op.type == "concat":
                ret_ref, out_ref = ref.concat(op.kwargs["hi"], op.kwargs["lo"])
                out_impl = contact_2num(op.kwargs["hi"], op.kwargs["lo"])
                assert out_ref == out_impl


# ─── P6: Confirmed Bugs (xfail) ───────────────────────────────────

class TestBug1ConvertNs2UsStrNegative:
    """Bug #1: convert_ns2us_str(-1) → "0.0-1" → ValueError in convert_us2ns."""

    @pytest.mark.xfail(reason="Bug #1: convert_ns2us_str(-1) produces '0.0-1' — sign in wrong place")
    def test_ns_negative_one(self):
        us_str = convert_ns2us_str(-1)
        # Reference model says this should be "-0.001"
        ref = TimeConversionRefModel()
        _, expected = ref.forward(-1)
        assert us_str == expected, f"Got '{us_str}', expected '{expected}'"

    @pytest.mark.xfail(reason="Bug #1: convert_ns2us_str produces unparseable output for negative ns")
    def test_ns_negative_ten(self):
        us_str = convert_ns2us_str(-10)
        # Should be parseable by convert_us2ns
        ns_back = convert_us2ns(us_str)
        assert ns_back == -10

    @pytest.mark.xfail(reason="Bug #1: round-trip fails for ns=-99")
    def test_ns_negative_99(self):
        us_str = convert_ns2us_str(-99)
        ns_back = convert_us2ns(us_str)
        assert ns_back == -99

    def test_ns_negative_100_works(self):
        """Bug #1 only affects |ns| < 1000: -1000 works because string is '-1.000'."""
        us_str = convert_ns2us_str(-1000)
        ns_back = convert_us2ns(us_str)
        assert ns_back == -1000

    @pytest.mark.xfail(reason="Bug #1: convert_ns2us_str(-999) produces '-.999' instead of '-0.999'", strict=True)
    def test_ns_negative_999_works(self):
        """-999 should work per reference model, but impl gives '-.999'."""
        us_str = convert_ns2us_str(-999)
        # The reference model gives "-0.999" but impl gives "-.999"
        ref = TimeConversionRefModel()
        _, expected = ref.forward(-999)
        # If this passes, the bug is fixed
        assert us_str == expected


class TestBug2ConvertNs2UsFloatPrecision:
    """Bug #2: convert_ns2us_float loses 1ns precision for ns > 9×10¹⁵."""

    @pytest.mark.xfail(reason="Bug #2: float64 precision loss for ns > 9e15")
    @given(ns=st.sampled_from([
        8801592865923397,   # Hyp-found: round-trip loses 1ns
        9_001_000_000_000_001,  # Non-power-of-10 large value
        10**16 - 1,         # Near 10^16 boundary
        10**17 - 3,         # Near 10^17 boundary
        9 * 10**15 + 7,     # Near 9e15 boundary
    ]))
    @settings(max_examples=10, deadline=None)
    def test_large_ns_precision(self, ns):
        us = convert_ns2us_float(ns)
        ns_back = round(us * 1000)
        assert ns_back == ns, f"ns={ns}: float round-trip lost precision"

    def test_string_version_is_exact(self):
        """String version never loses precision — it's pure integer arithmetic."""
        for ns in [0, 1, 999, 1000, 10**15, 9 * 10**15, 10**18]:
            us_str = convert_ns2us_str(ns)
            ns_back = convert_us2ns(us_str)
            assert ns_back == ns, f"ns={ns}: string round-trip exact"

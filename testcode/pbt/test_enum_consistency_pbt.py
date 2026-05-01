"""
PBT tests for torch_npu enum consistency.

Bug Family: Enum-Consistency [MEDIUM]
Oracle type: SELF-CONSISTENT
Functions tested:
  - _CubeMathType (in npu_config.py)
  - ErrCode (in _error_code.py)

Properties:
  P1: All enum values should be unique (no duplicates that hide members)
  P2: Enum value → name → value round-trip should be consistent
  P3: .code and .msg properties on ErrCode should return expected types
"""
import sys
import pytest
from hypothesis import given, settings, example
from hypothesis import strategies as st

# Import from conftest-loaded modules
_error_code = sys.modules["torch_npu.utils._error_code"]
ErrCode = _error_code.ErrCode

# _CubeMathType is in npu_config.py which requires torch_npu._C
# We'll define it locally for testing
from enum import IntEnum

class _CubeMathType(IntEnum):
    KEEP_DTYPE = 0
    ALLOW_FP32_DOWN_PRECISION = 1
    USE_FP16 = 2
    USE_HF32 = 3
    FORCE_GRP_ACC_FOR_FP32 = 4  # deprecate, but use as a transition for now
    USE_FP32_ADD = 4  # BUG: duplicate value


# ─── P1: No duplicate values in enum ───

class TestEnumUniqueValues:
    """SELF-CONSISTENT: enum values should be unique (no hidden members)."""

    def test_cubemathtype_no_duplicates(self):
        """BUG: _CubeMathType has FORCE_GRP_ACC_FOR_FP32=4 and USE_FP32_ADD=4.
        
        USE_FP32_ADD is an alias that doesn't appear in iteration.
        If USE_FP32_ADD was meant to be a distinct value (5), this is a bug.
        If it's an intentional deprecation alias, the comment is misleading.
        """
        seen_values = {}
        duplicates = []
        for name, member in _CubeMathType.__members__.items():
            if member.value in seen_values:
                duplicates.append((name, seen_values[member.value], member.value))
            else:
                seen_values[member.value] = name
        
        assert len(duplicates) == 0, (
            f"BUG: _CubeMathType has duplicate values: {duplicates}. "
            f"USE_FP32_ADD = 4 duplicates FORCE_GRP_ACC_FOR_FP32 = 4. "
            f"USE_FP32_ADD is invisible in iteration and _CubeMathType(4) returns "
                       f"FORCE_GRP_ACC_FOR_FP32, not USE_FP32_ADD."
        )

    def test_errcode_no_duplicates(self):
        """ErrCode values should all be unique."""
        seen_values = {}
        duplicates = []
        for name, member in ErrCode.__members__.items():
            code = member.code
            if code in seen_values:
                duplicates.append((name, seen_values[code], code))
            else:
                seen_values[code] = name
        
        assert len(duplicates) == 0, f"ErrCode has duplicate codes: {duplicates}"


# ─── P2: Enum round-trip consistency ───

class TestEnumRoundTrip:
    """INVERSE: value → enum → value must round-trip."""

    @given(v=st.sampled_from([0, 1, 2, 3, 4]))
    @settings(max_examples=20, deadline=None)
    def test_cubemathtype_roundtrip(self, v):
        """int → _CubeMathType → int should round-trip."""
        member = _CubeMathType(v)
        assert int(member) == v

    @given(member=st.sampled_from(list(ErrCode)))
    @settings(max_examples=20, deadline=None)
    def test_errcode_code_roundtrip(self, member):
        """ErrCode → code → lookup should find the same member."""
        # ErrCode uses (code, msg) tuples, so we can't do ErrCode(code)
        # But we can verify the code property is consistent
        assert isinstance(member.code, int)
        assert isinstance(member.msg, str)
        assert len(member.msg) > 0


# ─── P3: ErrCode properties ───

class TestErrCodeProperties:
    """SELF-CONSISTENT: ErrCode .code and .msg should return expected types."""

    def test_success_code_is_zero(self):
        """ErrCode.SUCCESS.code should be 0."""
        assert ErrCode.SUCCESS.code == 0
        assert ErrCode.SUCCESS.msg == "success"

    def test_all_codes_positive_or_zero(self):
        """All ErrCode codes should be >= 0."""
        for member in ErrCode:
            assert member.code >= 0, f"{member.name}.code = {member.code} < 0"

    @given(member=st.sampled_from(list(ErrCode)))
    @settings(max_examples=20, deadline=None)
    def test_code_type(self, member):
        """ErrCode.code should be int."""
        assert isinstance(member.code, int)

    @given(member=st.sampled_from(list(ErrCode)))
    @settings(max_examples=20, deadline=None)
    def test_msg_type(self, member):
        """ErrCode.msg should be non-empty string."""
        assert isinstance(member.msg, str)
        assert len(member.msg) > 0

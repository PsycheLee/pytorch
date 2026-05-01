"""
FSM reference model PBT tests for torch_npu enum consistency.

Bug Family: Enum-Consistency-Degenerate-FSM [MEDIUM]
Oracle type: Degenerate FSM (no computation transitions)
FSM states: single implicit state

Reference model: enum values should be unique, round-trip consistent,
and have expected property types. The "FSM" here is degenerate — 
no transitions to sequence, but the reference model pattern still applies
for comparison against expected behavior.
"""
import sys
import pytest
from hypothesis import given, settings, example
from hypothesis import strategies as st
from enum import IntEnum

# Import from conftest-loaded modules
_error_code = sys.modules["torch_npu.utils._error_code"]
ErrCode = _error_code.ErrCode


# ─── FSM Reference Model ─────────────────────────────────────────

class EnumRefModel:
    """
    Degenerate FSM reference model for enum consistency.
    
    No transitions (enums are constants). The model defines the
    EXPECTED properties that any well-formed enum must satisfy:
    - All values unique (unless explicitly aliased)
    - Round-trip: value → enum → value
    - Property types: code is int, msg is non-empty str
    """
    
    def __init__(self):
        self.state = "READY"
    
    def check_unique_values(self, enum_class):
        """All enum values should be unique."""
        seen = {}
        duplicates = []
        for name, member in enum_class.__members__.items():
            val = member.value if hasattr(member, 'value') else member
            if val in seen:
                duplicates.append((name, seen[val], val))
            else:
                seen[val] = name
        return len(duplicates) == 0, duplicates
    
    def check_roundtrip(self, enum_class, value):
        """int → enum → int must round-trip."""
        try:
            member = enum_class(value)
            return True, int(member) == value
        except (ValueError, KeyError):
            return False, False


# ─── Local enum for testing (requires torch_npu._C for import) ──

class _CubeMathType(IntEnum):
    KEEP_DTYPE = 0
    ALLOW_FP32_DOWN_PRECISION = 1
    USE_FP16 = 2
    USE_HF32 = 3
    FORCE_GRP_ACC_FOR_FP32 = 4
    USE_FP32_ADD = 4  # Bug #5: intentional deprecation alias


# ─── P1: FSM Consistency — enum values match model expectations ──

class TestFSMEnumConsistency:
    """Degenerate FSM: enum properties must match reference model."""

    def test_errcode_unique_values(self):
        """ErrCode values should all be unique — model says YES."""
        ref = EnumRefModel()
        unique, dupes = ref.check_unique_values(ErrCode)
        assert unique, f"ErrCode has duplicate values: {dupes}"

    def test_cubemathtype_has_duplicate(self):
        """Bug #5: _CubeMathType has FORCE_GRP_ACC_FOR_FP32=4 and USE_FP32_ADD=4.
        
        This is INTENTIONAL (deprecation alias, @unique removed). The model
        correctly identifies it as a duplicate, and the test documents that
        this is expected behavior, not a bug.
        """
        ref = EnumRefModel()
        unique, dupes = ref.check_unique_values(_CubeMathType)
        # Not asserting unique=True — this is a known intentional alias
        assert not unique, "Expected duplicate at value 4"
        assert any(d[2] == 4 for d in dupes), "Expected duplicate at value 4"

    @given(v=st.sampled_from([0, 1, 2, 3, 4]))
    @settings(max_examples=10, deadline=None)
    def test_cubemathtype_roundtrip(self, v):
        """Degenerate FSM: int → _CubeMathType → int round-trip."""
        ref = EnumRefModel()
        can_roundtrip, matches = ref.check_roundtrip(_CubeMathType, v)
        assert can_roundtrip
        assert matches

    @given(member=st.sampled_from(list(ErrCode)))
    @settings(max_examples=20, deadline=None)
    def test_errcode_properties(self, member):
        """Degenerate FSM: ErrCode members have expected property types."""
        assert isinstance(member.code, int)
        assert isinstance(member.msg, str)
        assert len(member.msg) > 0

    def test_success_code_is_zero(self):
        """ErrCode.SUCCESS.code should be 0."""
        assert ErrCode.SUCCESS.code == 0

    def test_all_codes_non_negative(self):
        """All ErrCode codes should be >= 0."""
        for member in ErrCode:
            assert member.code >= 0, f"{member.name}.code = {member.code}"


# ─── P2: Confirmed Bug (xfail — intentional alias) ──────────────

class TestBug5CubeMathTypeDuplicate:
    """Bug #5: reclassified as intentional deprecation alias."""

    @pytest.mark.xfail(reason="Bug #5: intentional deprecation alias, not a bug")
    def test_unique_values(self):
        """_CubeMathType should have unique values — but doesn't by design."""
        seen = {}
        for name, member in _CubeMathType.__members__.items():
            if member.value in seen:
                pytest.fail(
                    f"Duplicate: {name}={member.value} aliases {seen[member.value]}"
                )
            seen[member.value] = name

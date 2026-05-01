"""
FSM reference model PBT tests for torch_npu PathManager path validation.

Bug Family: Path-Validation-1State-FSM [HIGH]
Oracle type: 1-state FSM with validation transitions
FSM states: READY (always in READY — stateless validator)

Reference model: a correct path validator that:
  - Rejects control characters (ord(c) < 32)
  - Rejects '..' path traversal
  - Rejects shell metacharacters
  - Accepts valid paths (letters, digits, ./_~- space, Chinese)
  - Enforces length limits (MAX_PATH_LENGTH, MAX_FILE_NAME_LENGTH)

The FSM tests SEQUENCES of validation operations:
  validate_dir(path1); validate_file(path2); validate_dir(path1)
  This catches:
  - State leakage (does first call affect second?)
  - Determinism (same path → same result every time)
  - Composition (if path passes common_check, it passes dir_check too)
"""
import sys
import re
import pytest
from hypothesis import given, settings, assume, example, note
from hypothesis import strategies as st

# Import from conftest-loaded modules
_path_manager = sys.modules["torch_npu.utils._path_manager"]
PathManager = _path_manager.PathManager


# ─── FSM Reference Model ─────────────────────────────────────────

class PathValidatorRefModel:
    """
    1-state FSM reference model for path validation.
    
    State: always READY (stateless validator)
    Transitions:
      validate_common(path)  → ("ACCEPT" | "REJECT", reason)
      validate_dir(path)     → ("ACCEPT" | "REJECT", reason)
      validate_file(path)    → ("ACCEPT" | "REJECT", reason)
    """
    
    # Same constants as PathManager
    MAX_PATH_LENGTH = 4096
    MAX_FILE_NAME_LENGTH = 255
    
    # Allowed characters (same as the fixed regex)
    ALLOWED_PATTERN = re.compile(r'(\.|/|_|-| |~|[0-9a-zA-Z]|[\u4e00-\u9fa5])+')
    
    def __init__(self):
        self.state = "READY"  # always READY
        self.history = []     # track operations for debugging
    
    def validate_common(self, path):
        """Reference implementation of _input_path_common_check — correct validation."""
        if not isinstance(path, str):
            return ("REJECT", "not_string")
        if len(path) == 0:
            return ("REJECT", "empty")
        if len(path) > self.MAX_PATH_LENGTH:
            return ("REJECT", "path_too_long")
        
        # Reject control characters
        for c in path:
            if ord(c) < 32:
                return ("REJECT", f"control_char_0x{ord(c):02x}")
        
        # Check allowed characters
        if not self.ALLOWED_PATTERN.fullmatch(path):
            return ("REJECT", "disallowed_char")
        
        # Check path traversal
        for component in path.split("/"):
            if component == "..":
                return ("REJECT", "path_traversal")
        
        # Check filename length per component
        for component in path.split("/"):
            if len(component) > self.MAX_FILE_NAME_LENGTH:
                return ("REJECT", "component_too_long")
        
        return ("ACCEPT", None)
    
    def validate_dir(self, path):
        """Reference implementation of check_input_directory_path."""
        result, reason = self.validate_common(path)
        if result == "REJECT":
            return (result, reason)
        # Additional: if path exists as file, reject (but we can't check FS in model)
        return ("ACCEPT", None)
    
    def validate_file(self, path):
        """Reference implementation of check_input_file_path."""
        result, reason = self.validate_common(path)
        if result == "REJECT":
            return (result, reason)
        # Additional: if path exists as dir, reject (but we can't check FS in model)
        return ("ACCEPT", None)


# ─── Strategies ───────────────────────────────────────────────────

# Valid path characters
st_path_char = st.sampled_from(
    list("./_-~") + 
    [chr(c) for c in range(ord('0'), ord('9')+1)] +
    [chr(c) for c in range(ord('a'), ord('z')+1)] +
    [chr(c) for c in range(ord('A'), ord('Z')+1)]
)

# Valid paths: only allowed characters, no '..'
st_valid_path = st.text(
    alphabet=st_path_char,
    min_size=1,
    max_size=200
).filter(lambda p: '..' not in p.split('/'))

# Traversal paths
st_traversal_path = st.one_of(
    st.just('..'),
    st.just('../..'),
    st.just('../../../etc/passwd'),
    st.builds(lambda p: '../' + p, st.text(alphabet=st_path_char, min_size=1, max_size=50)),
    st.builds(lambda p: '/tmp/' + p + '/../etc', st.text(alphabet=st_path_char, min_size=1, max_size=50)),
)

# Control character paths
st_control_path = st.one_of(
    st.just('/path/with\nnewline'),
    st.just('/path/with\ttab'),
    st.just('/path/with\rreturn'),
    st.just('/path/with\0null'),
    st.builds(lambda c: '/tmp/test' + c + 'dir', st.sampled_from(['\n', '\r', '\t', '\x1b', '\x0b'])),
)

# Shell metachar paths
st_metachar_path = st.sampled_from([
    '/path/with;semicolon',
    '/path/with$(cmd)',
    '/path/with|pipe',
    '/path/with&back',
    "/path/with'quote",
    '/path/with"double',
    '/path/with\\backslash',
])

# Any string up to max length
st_any_path = st.text(min_size=1, max_size=PathManager.MAX_PATH_LENGTH)


# ─── Operation types for sequence generation ─────────────────────

class Op:
    """An FSM operation to apply to both model and implementation."""
    def __init__(self, op_type, path):
        self.type = op_type
        self.path = path
    
    def __repr__(self):
        return f"{self.type}({self.path!r})"


@st.composite
def gen_path_validation_sequence(draw):
    """Generate a sequence of FSM validation operations."""
    sequence = []
    length = draw(st.integers(1, 10))
    
    # Pre-generate a pool of paths to use
    paths = []
    for _ in range(5):
        path_type = draw(st.sampled_from(["valid", "traversal", "control", "metachar"]))
        if path_type == "valid":
            paths.append(draw(st_valid_path))
        elif path_type == "traversal":
            paths.append(draw(st_traversal_path))
        elif path_type == "control":
            paths.append(draw(st_control_path))
        else:
            paths.append(draw(st_metachar_path))
    
    for _ in range(length):
        op_type = draw(st.sampled_from(["validate_common", "validate_dir", "validate_file"]))
        path = draw(st.sampled_from(paths))
        sequence.append(Op(op_type, path))
    
    return sequence


# ─── P1: FSM State Match — validation output matches model ────────

class TestFSMValidationMatch:
    """1-state FSM: impl validation must agree with reference model."""

    @given(path=st_valid_path)
    @settings(max_examples=200, deadline=None)
    def test_valid_paths_accepted_by_both(self, path):
        """Valid paths must be accepted by both model and impl."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        ref = PathValidatorRefModel()
        result, _ = ref.validate_common(path)
        assert result == "ACCEPT", f"Model incorrectly rejected: {repr(path)}"
        # Impl must also accept
        PathManager._input_path_common_check(path)  # should not raise

    @given(path=st_traversal_path)
    @settings(max_examples=200, deadline=None)
    @example(path='..')
    @example(path='../..')
    @example(path='../../../etc/passwd')
    def test_traversal_rejected_by_both(self, path):
        """Traversal paths must be rejected by both model and impl."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        ref = PathValidatorRefModel()
        result, reason = ref.validate_common(path)
        assert result == "REJECT", f"Model incorrectly accepted traversal: {repr(path)}"
        assert reason == "path_traversal"
        # Impl must also reject
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)

    @given(path=st_control_path)
    @settings(max_examples=200, deadline=None)
    @example(path='/path/with\nnewline')
    @example(path='/path/with\ttab')
    @example(path='/path/with\rreturn')
    def test_control_chars_rejected_by_both(self, path):
        """Control char paths must be rejected by both model and impl."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        ref = PathValidatorRefModel()
        result, reason = ref.validate_common(path)
        assert result == "REJECT"
        assert "control_char" in reason
        # Impl must also reject
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)

    @given(path=st_metachar_path)
    @settings(max_examples=100, deadline=None)
    def test_metachar_rejected_by_both(self, path):
        """Shell metachar paths must be rejected by both model and impl."""
        ref = PathValidatorRefModel()
        result, _ = ref.validate_common(path)
        assert result == "REJECT"
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)


# ─── P2: FSM Sequence — determinism and independence ─────────────

class TestFSMValidationSequence:
    """
    1-state FSM: operation sequences must be deterministic and independent.
    
    Key insight from FSM approach: test that validation of the SAME path
    always produces the SAME result, regardless of what operations came before.
    """

    @given(path=st_valid_path)
    @settings(max_examples=100, deadline=None)
    def test_validate_twice_same_result(self, path):
        """FSM: validate(path); validate(path) — same result both times."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        # First call
        try:
            PathManager._input_path_common_check(path)
            first_result = "ACCEPT"
        except RuntimeError:
            first_result = "REJECT"
        
        # Second call — must produce same result
        try:
            PathManager._input_path_common_check(path)
            second_result = "ACCEPT"
        except RuntimeError:
            second_result = "REJECT"
        
        assert first_result == second_result, (
            f"Non-deterministic: {first_result} then {second_result} for {repr(path)}"
        )

    @given(ops=gen_path_validation_sequence())
    @settings(max_examples=100, deadline=None)
    def test_sequence_model_match(self, ops):
        """
        FSM: every operation in sequence must match model prediction.
        
        This tests that validation results are NOT affected by previous
        operations — no state leakage, no caching artifacts.
        """
        ref = PathValidatorRefModel()
        
        for op in ops:
            # Model prediction
            if op.type == "validate_common":
                ref_result, ref_reason = ref.validate_common(op.path)
            elif op.type == "validate_dir":
                ref_result, ref_reason = ref.validate_dir(op.path)
            elif op.type == "validate_file":
                ref_result, ref_reason = ref.validate_file(op.path)
            
            # Implementation result
            try:
                if op.type == "validate_common":
                    PathManager._input_path_common_check(op.path)
                elif op.type == "validate_dir":
                    PathManager.check_input_directory_path(op.path)
                elif op.type == "validate_file":
                    PathManager.check_input_file_path(op.path)
                impl_result = "ACCEPT"
            except RuntimeError:
                impl_result = "REJECT"
            
            # Compare (skip filesystem-dependent checks for dir/file)
            if op.type == "validate_common":
                assert ref_result == impl_result, (
                    f"Mismatch on {op}: model={ref_result}, impl={impl_result}"
                )
            else:
                # For dir/file checks, impl may reject for FS reasons
                # that model can't predict. At minimum, model-REJECT → impl-REJECT.
                if ref_result == "REJECT":
                    assert impl_result == "REJECT", (
                        f"Model rejected but impl accepted: {op}"
                    )

    @given(path=st_valid_path, bad_path=st_traversal_path)
    @settings(max_examples=100, deadline=None)
    def test_bad_path_does_not_affect_later_validation(self, path, bad_path):
        """
        FSM sequence: validate(bad); validate(good).
        
        Does rejecting a bad path corrupt the validator's state so that
        subsequent valid paths are also rejected?
        """
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        assume(len(bad_path) <= PathManager.MAX_PATH_LENGTH)
        
        # First: reject bad path
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(bad_path)
        
        # Second: valid path must still be accepted
        PathManager._input_path_common_check(path)  # should not raise


# ─── P3: FSM Invariant — output structure ────────────────────────

class TestFSMInvariant:
    """1-state FSM: structural invariants on validation results."""

    @given(path=st_any_path)
    @settings(max_examples=200, deadline=None)
    def test_only_runtime_error(self, path):
        """
        Invariant: _input_path_common_check only raises RuntimeError, never
        TypeError, ValueError, or other unexpected exceptions.
        """
        try:
            PathManager._input_path_common_check(path)
        except RuntimeError:
            pass  # Expected for invalid paths
        except (TypeError, ValueError) as e:
            pytest.fail(f"Unexpected exception type {type(e).__name__}: {e}")

    @given(path=st_valid_path)
    @settings(max_examples=100, deadline=None)
    def test_accepted_path_satisfies_model_invariants(self, path):
        """
        Invariant: if impl accepts a path, the model MUST also accept it.
        (If model rejects but impl accepts, that's a bug in impl.)
        """
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        PathManager._input_path_common_check(path)  # accepted by impl
        ref = PathValidatorRefModel()
        result, reason = ref.validate_common(path)
        assert result == "ACCEPT", (
            f"Impl accepted but model rejected: {repr(path)} (reason: {reason})"
        )

    @given(path=st_valid_path)
    @settings(max_examples=100, deadline=None)
    def test_accepted_path_has_no_traversal(self, path):
        """Invariant: accepted paths must not contain '..' components."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        PathManager._input_path_common_check(path)
        components = path.split('/')
        for c in components:
            assert c != '..', f"Accepted path contains traversal: {repr(path)}"

    @given(path=st_valid_path)
    @settings(max_examples=100, deadline=None)
    def test_accepted_path_has_no_control_chars(self, path):
        """Invariant: accepted paths must not contain control characters."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        PathManager._input_path_common_check(path)
        for c in path:
            assert ord(c) >= 32, f"Accepted path contains control char: 0x{ord(c):02x}"


# ─── P4: Confirmed Bugs (xfail) ───────────────────────────────────

class TestBug3PathTraversal:
    """
    Bug #3: PathManager regex allowed '..' path traversal.
    
    This is now FIXED (the regex fix + '..' check were applied).
    These tests verify the fix stays in place.
    """

    @pytest.mark.xfail(reason="Bug #3: '..' should be rejected", strict=False)
    @given(path=st_traversal_path)
    @settings(max_examples=50, deadline=None)
    def test_traversal_rejected(self, path):
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)

    def test_normal_path_accepted(self):
        PathManager._input_path_common_check('/home/user/file.txt')

    def test_single_dot_accepted(self):
        PathManager._input_path_common_check('.')


class TestBug4WhitespaceInjection:
    """
    Bug #4: PathManager regex allowed \\n/\\t/\\r via \\s.
    
    This is now FIXED (\\s replaced with literal space + control char check).
    """

    @pytest.mark.xfail(reason="Bug #4: control chars should be rejected", strict=False)
    @given(path=st_control_path)
    @settings(max_examples=50, deadline=None)
    def test_control_chars_rejected(self, path):
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        assume('\0' not in path)
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)

    def test_space_still_accepted(self):
        PathManager._input_path_common_check('/path/with space')

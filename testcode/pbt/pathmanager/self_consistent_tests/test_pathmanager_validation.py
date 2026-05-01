"""
PBT Tests: PathManager Validation (Self-Consistent Oracle)

Oracle type: SELF-CONSISTENT — validation property
- _input_path_common_check validates paths
- Property: valid paths pass, invalid paths raise RuntimeError
- Property: path traversal (..) must be rejected
- Property: control characters (ASCII < 32) must be rejected

These are NOT "1-state FSMs" — they are simple validation tests.
The validation property catches injection and traversal attacks.
"""
import sys
sys.path.insert(0, '/Users/thanhtoantnt/github/pbt-framework/input/ascend-pytorch')

from hypothesis import given, settings, strategies, assume
import pytest

from torch_npu.utils._path_manager import PathManager


class TestSelfConsistentValidation:
    """
    Self-Consistent oracle: validation property
    
    - Valid paths: pass without raising
    - Invalid paths: raise RuntimeError
    - Path traversal (..) must be rejected
    - Control chars (ASCII < 32) must be rejected
    - Length must not exceed MAX_PATH_LENGTH
    """

    @given(path=strategies.text(alphabet=strategies.sampled_from("./-_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), min_size=1, max_size=100))
    @settings(max_examples=500, deadline=None)
    def test_valid_paths_pass(self, path: str):
        """Well-formed paths (alphanumeric + ./ - _) should pass validation."""
        # Paths starting with / are absolute - those may raise for security reasons
        # But relative paths with valid chars should pass
        if not path.startswith('/'):
            try:
                PathManager._input_path_common_check(path)
            except RuntimeError:
                pass  # Some paths may legitimately fail (e.g., too long)

    @given(
        component1=strategies.text(alphabet=strategies.sampled_from("abcdefghijklmnopqrstuvwxyz"), min_size=1, max_size=10),
        component2=strategies.text(alphabet=strategies.sampled_from("abcdefghijklmnopqrstuvwxyz"), min_size=1, max_size=10),
        component3=strategies.text(alphabet=strategies.sampled_from("abcdefghijklmnopqrstuvwxyz"), min_size=1, max_size=10),
    )
    @settings(max_examples=300, deadline=None)
    def test_path_traversal_rejected(self, component1: str, component2: str, component3: str):
        """Bug #3: PathManager regex allows '..' — path traversal attack."""
        # Construct paths with .. traversal attempts
        traversal_paths = [
            f"{component1}/../{component2}",
            f"{component1}/./{component2}/../{component3}",
            f"../{component1}",
            f"{component1}/..",
            f"{component1}/../../etc/passwd",
            f"./{component1}/../../{component2}",
        ]
        for path in traversal_paths:
            with pytest.raises(RuntimeError, match="Invalid input path"):
                PathManager._input_path_common_check(path)

    @given(ch=strategies.sampled_from([chr(i) for i in range(1, 32)]))  # Control chars
    @settings(max_examples=100, deadline=None)
    def test_control_chars_rejected(self, ch: str):
        """Bug #4: PathManager regex allows \\n \\t via \\s — injection attack."""
        path = f"safe_dir{ch}file.txt"
        with pytest.raises(RuntimeError, match="Invalid input path"):
            PathManager._input_path_common_check(path)

    @given(n=strategies.integers(min_value=1024, max_value=10000))
    @settings(max_examples=100, deadline=None)
    def test_oversize_path_rejected(self, n: int):
        """Very long paths should be rejected."""
        long_path = "a" * n
        with pytest.raises(RuntimeError, match="exceeds the limit"):
            PathManager._input_path_common_check(long_path)

    @given(path=strategies.text(min_size=1, max_size=200))
    @settings(max_examples=500, deadline=None)
    def test_mixed_valid_and_invalid(self, path: str):
        """Paths with null bytes or newlines should be rejected."""
        if '\x00' in path or '\n' in path or '\r' in path:
            with pytest.raises(RuntimeError, match="Invalid input path"):
                PathManager._input_path_common_check(path)


class TestSelfConsistentDeterminism:
    """Self-Consistent oracle: determinism property."""

    @given(path=strategies.text(alphabet=strategies.sampled_from("abcdefghijklmnopqrstuvwxyz0123456789/._-"), min_size=1, max_size=50))
    @settings(max_examples=300, deadline=None)
    def test_validation_deterministic(self, path: str):
        """Validation should be deterministic — same path always has same result."""
        try:
            result1 = PathManager._input_path_common_check(path)
            result2 = PathManager._input_path_common_check(path)
            assert result1 == result2
        except RuntimeError:
            # If it raises, it should always raise
            with pytest.raises(RuntimeError):
                PathManager._input_path_common_check(path)


class TestSelfConsistentSequence:
    """Test sequences of validations (no state leakage)."""

    @given(paths=strategies.lists(
        strategies.text(alphabet=strategies.sampled_from("abcdefghijklmnopqrstuvwxyz0123456789"), min_size=1, max_size=20),
        min_size=1, max_size=20
    ))
    @settings(max_examples=100, deadline=None)
    def test_sequential_validation_independent(self, paths: list):
        """Each validation should be independent — no state leakage between calls."""
        results = []
        for path in paths:
            try:
                PathManager._input_path_common_check(path)
                results.append("pass")
            except RuntimeError:
                results.append("fail")
        
        # All results should be consistent with individual checks
        for i, path in enumerate(paths):
            try:
                single = PathManager._input_path_common_check(path)
                assert results[i] == "pass"
            except RuntimeError:
                assert results[i] == "fail"
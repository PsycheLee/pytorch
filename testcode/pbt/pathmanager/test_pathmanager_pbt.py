"""
PBT tests for torch_npu PathManager path validation.

Bug Family: Path-Validation-Security [HIGH]
Oracle type: SELF-CONSISTENT + CRASH-ONLY
Functions tested:
  - PathManager._input_path_common_check
  - PathManager.check_input_directory_path
  - PathManager.check_input_file_path

Properties:
  P1: Accepted paths must not contain '..' (path traversal) [SELF-CONSISTENT]
  P2: Accepted paths must not contain control characters (\n, \r, \t) [SELF-CONSISTENT]
  P3: Accepted paths must have each component <= MAX_FILE_NAME_LENGTH [SELF-CONSISTENT]
  P4: Accepted paths must have total length <= MAX_PATH_LENGTH [SELF-CONSISTENT]
  P5: _input_path_common_check must not raise TypeError or ValueError on any string [CRASH-ONLY]
  P6: Known-valid paths should be accepted [INVERSE/NORMAL]
  P7: Known-dangerous paths should be rejected [NEGATIVE/DENYLIST]
"""
import sys
import re
import pytest
from hypothesis import given, settings, assume, example
from hypothesis import strategies as st

# Import from conftest-loaded modules
_path_manager = sys.modules["torch_npu.utils._path_manager"]
PathManager = _path_manager.PathManager


# ─── Strategies ───

# Valid path characters (the regex accepts these)
st_path_char = st.sampled_from(
    list("./_-~") + 
    [chr(c) for c in range(ord('0'), ord('9')+1)] +
    [chr(c) for c in range(ord('a'), ord('z')+1)] +
    [chr(c) for c in range(ord('A'), ord('Z')+1)]
)

# Valid paths: only characters from the regex-allowed set
st_valid_path = st.text(
    alphabet=st_path_char,
    min_size=1,
    max_size=200
).filter(lambda p: not p.startswith('..') and '..' not in p.split('/'))

# Paths with traversal: contain '..' component
st_traversal_path = st.one_of(
    st.builds(lambda p: '../' + p, st.text(alphabet=st_path_char, min_size=1, max_size=50)),
    st.builds(lambda p: '/tmp/' + p + '/../etc/passwd', st.text(alphabet=st_path_char, min_size=1, max_size=50)),
    st.builds(lambda p: p + '/../../shadow', st.text(alphabet=st_path_char, min_size=1, max_size=50)),
    st.just('../../../etc/passwd'),
    st.just('/normal/../../../etc/shadow'),
    st.just('..'),
    st.just('../..'),
)

# Paths with control characters
st_control_char_path = st.one_of(
    st.builds(lambda p: '/tmp/' + p, st.text(
        alphabet=st.sampled_from(['\n', '\r', '\t', '\0', '\\']),
        min_size=1, max_size=5
    )),
    st.just('/path/with\nnewline'),
    st.just('/path/with\ttab'),
    st.just('/path/with\rreturn'),
    st.just('/path/with\0null'),
)

# Any string up to MAX_PATH_LENGTH
st_any_path = st.text(
    min_size=1,
    max_size=PathManager.MAX_PATH_LENGTH
)

# Overlength paths
st_overlength_path = st.text(
    min_size=PathManager.MAX_PATH_LENGTH + 1,
    max_size=PathManager.MAX_PATH_LENGTH + 100
)


# ─── P1: Accepted paths must not contain '..' traversal ───

class TestPathTraversalRejected:
    """SELF-CONSISTENT: if a path passes validation, it should not be traversable."""

    @given(path=st_traversal_path)
    @settings(max_examples=200, deadline=None)
    def test_traversal_paths_rejected(self, path):
        """Paths containing '..' components should be rejected by validation."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)

    @given(path=st_traversal_path)
    @settings(max_examples=100, deadline=None)
    @example(path='../../../etc/passwd')
    @example(path='..')
    @example(path='../..')
    def test_traversal_not_accepted(self, path):
        """BUG: '../../../etc/passwd' PASSES validation — path traversal vulnerability.
        
        Root cause: The regex (\\.|/|_|-|\\s|[~0-9a-zA-Z]|[\\u4e00-\\u9fa5])+
        allows '.' and '/' individually but never checks for '..' sequences.
        """
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        try:
            PathManager._input_path_common_check(path)
            # If we get here, the path was ACCEPTED — this is the BUG
            # Check if it actually contains '..' traversal
            components = path.split('/')
            has_traversal = any(c == '..' for c in components)
            assert not has_traversal, (
                f"BUG: Path with '..' traversal accepted: '{path}' "
                f"(components: {components})"
            )
        except RuntimeError:
            pass  # Correctly rejected


# ─── P2: Accepted paths must not contain control characters ───

class TestControlCharsRejected:
    """SELF-CONSISTENT: if a path passes validation, it should not contain \\n/\\r/\\t."""

    @given(path=st_control_char_path)
    @settings(max_examples=200, deadline=None)
    def test_control_chars_not_accepted(self, path):
        """BUG: Paths with \\n/\\t/\\r may PASS validation via \\s in regex.
        
        Root cause: The regex includes \\s which matches \\n, \\r, \\t.
        These characters enable log injection and config file corruption.
        """
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        assume('\0' not in path)  # null bytes are correctly rejected by regex
        
        try:
            PathManager._input_path_common_check(path)
            # If we get here, check if it actually contains control chars
            has_control = any(c in path for c in '\n\r\t')
            assert not has_control, (
                f"BUG: Path with control character accepted: {repr(path)}"
            )
        except RuntimeError:
            pass  # Correctly rejected

    @given(path=st.just('/path/with\nnewline'))
    @settings(max_examples=10, deadline=None)
    def test_newline_explicitly(self, path):
        """Explicit test: newline in path should be rejected."""
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)

    @given(path=st.just('/path/with\ttab'))
    @settings(max_examples=10, deadline=None)
    def test_tab_explicitly(self, path):
        """Explicit test: tab in path should be rejected."""
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)


# ─── P5: Never crashes on any string input ───

class TestPathManagerNoCrash:
    """CRASH-ONLY: PathManager must not raise TypeError/ValueError on any string."""

    @given(path=st_any_path)
    @settings(max_examples=200, deadline=None)
    def test_common_check_no_unexpected_crash(self, path):
        """_input_path_common_check should only raise RuntimeError, never TypeError/ValueError."""
        try:
            PathManager._input_path_common_check(path)
        except RuntimeError:
            pass  # Expected for invalid paths
        except (TypeError, ValueError) as e:
            pytest.fail(f"Unexpected exception type {type(e).__name__}: {e}")

    @given(path=st_overlength_path)
    @settings(max_examples=50, deadline=None)
    def test_overlength_path_raises_runtime_error(self, path):
        """Overlength paths should raise RuntimeError, not crash."""
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)


# ─── P6: Known-valid paths should be accepted ───

class TestValidPathsAccepted:
    """INVERSE: paths that are genuinely safe should pass validation."""

    @given(path=st_valid_path)
    @settings(max_examples=200, deadline=None)
    def test_valid_paths_accepted(self, path):
        """Valid paths (no traversal, no control chars) should be accepted."""
        assume(len(path) <= PathManager.MAX_PATH_LENGTH)
        assume(len(path) > 0)
        # Should not raise
        PathManager._input_path_common_check(path)

    @given(path=st.one_of(
        st.just('/home/user/file.txt'),
        st.just('/tmp/test_dir/sub'),
        st.just('relative/path'),
        st.just('/path/with-dash/under_score'),
        st.just('/path/with space'),
    ))
    @settings(max_examples=50, deadline=None)
    def test_common_paths_accepted(self, path):
        """Common safe path patterns should be accepted."""
        PathManager._input_path_common_check(path)


# ─── P7: Known-dangerous paths should be rejected ───

class TestDangerousPathsRejected:
    """NEGATIVE/DENYLIST: dangerous path patterns must be rejected."""

    @given(path=st.one_of(
        st.just('/path/with;semicolon'),
        st.just('/path/with$(command)'),
        st.just('/path/with`backtick`'),
        st.just('/path/with|pipe'),
        st.just('/path/with&ampersand'),
        st.just("/path/with'quote"),
        st.just('/path/with"doublequote'),
        st.just('/path/with\\backslash'),
        st.just('/path/with{brace}'),
        st.just('/path/with[bracket]'),
        st.just('/path/with<angle>'),
        st.just('/path/with=equals'),
        st.just('/path/with+plus'),
    ))
    @settings(max_examples=100, deadline=None)
    def test_shell_metachar_paths_rejected(self, path):
        """Paths with shell metacharacters should be rejected."""
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check(path)

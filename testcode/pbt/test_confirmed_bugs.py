"""
Confirmed bug tests for torch_npu — plain pytest, no Hypothesis.
Each test reproduces a PBT-discovered bug with a fixed, minimal input.
Must FAIL (xfail) until the bugs are fixed.
"""
import sys
import pytest

# Import from conftest-loaded modules
_constant = sys.modules["torch_npu.profiler.analysis.prof_common_func._constant"]
_path_manager = sys.modules["torch_npu.utils._path_manager"]
PathManager = _path_manager.PathManager


# ─── Bug 1: convert_ns2us_str crashes on negative ns (-1 to -99) ───

class TestBug1ConvertNs2UsStrNegative:
    """MEDIUM: convert_ns2us_str(-1) → '0.0-1' → ValueError in convert_us2ns.
    
    Root cause: For negative ns where str(ns) has length ≤ 3 (i.e., -1 to -99),
    the minus sign gets embedded inside the decimal representation:
      -1 → '0.0-1' (not a number), -10 → '0.-10' (not a number)
    For -100 to -999 (len=4), the minus stays in the integer part and works.
    The float version (convert_ns2us_float) handles all negatives correctly.
    
    Falsifying example: ns=-1 (from Hypothesis)
    """

    @pytest.mark.xfail(reason="BUG: convert_ns2us_str(-1) produces '0.0-1' → ValueError")
    def test_ns_negative_one(self):
        us_str = _constant.convert_ns2us_str(-1)
        ns_back = _constant.convert_us2ns(us_str)
        assert ns_back == -1

    @pytest.mark.xfail(reason="BUG: convert_ns2us_str(-10) produces '0.-10' → ValueError")
    def test_ns_negative_ten(self):
        us_str = _constant.convert_ns2us_str(-10)
        ns_back = _constant.convert_us2ns(us_str)
        assert ns_back == -10

    @pytest.mark.xfail(reason="BUG: convert_ns2us_str(-99) produces '0.-99' → ValueError")
    def test_ns_negative_99(self):
        us_str = _constant.convert_ns2us_str(-99)
        ns_back = _constant.convert_us2ns(us_str)
        assert ns_back == -99

    def test_ns_negative_100_works(self):
        """-100 has str len 4 > 3, so it enters the correct branch."""
        us_str = _constant.convert_ns2us_str(-100)
        ns_back = _constant.convert_us2ns(us_str)
        assert ns_back == -100

    def test_ns_negative_999_works(self):
        """-999 has str len 4 > 3, works correctly."""
        us_str = _constant.convert_ns2us_str(-999)
        ns_back = _constant.convert_us2ns(us_str)
        assert ns_back == -999

    def test_float_version_handles_all_negatives(self):
        """convert_ns2us_float handles negatives correctly — reference impl."""
        for ns in [-1, -10, -99, -100, -999]:
            us = _constant.convert_ns2us_float(ns)
            ns_back = round(us * 1000)
            assert ns_back == ns, f"Float version failed for ns={ns}"


# ─── Bug 2: convert_ns2us_float precision loss at large values ───

class TestBug2ConvertNs2UsFloatPrecision:
    """LOW: convert_ns2us_float loses 1ns precision for values > ~9×10^15.
    
    Root cause: float64 division `ns / 1000` loses precision above 2^53.
    The string version (convert_ns2us_str) is exact because it uses string math.
    
    Falsifying example: ns=8801592865923397 (from Hypothesis)
    """

    @pytest.mark.xfail(reason="BUG: float precision loss at ns=8801592865923397")
    def test_large_ns_precision(self):
        ns = 8801592865923397
        us = _constant.convert_ns2us_float(ns)
        ns_back = round(us * 1000)
        assert ns_back == ns

    def test_string_version_is_exact(self):
        """String version is exact for the same value."""
        ns = 8801592865923397
        us_str = _constant.convert_ns2us_str(ns)
        ns_back = _constant.convert_us2ns(us_str)
        assert ns_back == ns


# ─── Bug 3: PathManager allows path traversal ───

class TestBug3PathTraversal:
    """HIGH: PathManager._input_path_common_check accepts '../../../etc/passwd'.
    
    Root cause: Regex (\\.|/|_|-|\\s|[~0-9a-zA-Z]|[\\u4e00-\\u9fa5])+ allows
    '.' and '/' individually but never checks for '..' sequences.
    The function checks for symlinks (security intent) but misses traversal.
    
    Falsifying example: path='..' (from Hypothesis)
    """

    @pytest.mark.xfail(reason="BUG: '..' path traversal passes PathManager validation")
    def test_dotdot_rejected(self):
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check('..')

    @pytest.mark.xfail(reason="BUG: deep path traversal passes PathManager validation")
    def test_deep_traversal_rejected(self):
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check('../../../etc/passwd')

    @pytest.mark.xfail(reason="BUG: midpath traversal passes PathManager validation")
    def test_midpath_traversal_rejected(self):
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check('/tmp/../../../etc/shadow')

    def test_normal_path_accepted(self):
        PathManager._input_path_common_check('/home/user/file.txt')

    def test_single_dot_accepted(self):
        """'.' (current directory) is valid."""
        PathManager._input_path_common_check('.')


# ─── Bug 4: PathManager allows whitespace injection ───

class TestBug4WhitespaceInjection:
    """MEDIUM: PathManager regex allows \\n/\\t/\\r via \\s pattern.
    
    Root cause: \\s in regex matches [ \\t\\n\\r\\f\\v], but only space ( )
    should be valid in file paths. Newlines enable log/CSV injection.
    
    Falsifying example: path='/path/with\\nnewline' (from Hypothesis)
    """

    @pytest.mark.xfail(reason="BUG: newline in path passes PathManager validation")
    def test_newline_rejected(self):
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check('/path/with\nnewline')

    @pytest.mark.xfail(reason="BUG: tab in path passes PathManager validation")
    def test_tab_rejected(self):
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check('/path/with\ttab')

    @pytest.mark.xfail(reason="BUG: carriage return in path passes PathManager validation")
    def test_cr_rejected(self):
        with pytest.raises(RuntimeError):
            PathManager._input_path_common_check('/path/with\rreturn')

    def test_space_accepted(self):
        """Space in path should be accepted."""
        PathManager._input_path_common_check('/path/with space')


# ─── Bug 5: _CubeMathType duplicate enum value ───

class TestBug5CubeMathTypeDuplicate:
    """LOW: USE_FP32_ADD = 4 duplicates FORCE_GRP_ACC_FOR_FP32 = 4.
    
    USE_FP32_ADD is invisible in iteration. _CubeMathType(4) returns
    FORCE_GRP_ACC_FOR_FP32, not USE_FP32_ADD. Likely should be value 5.
    
    Source: torch_npu/npu/npu_config.py:64-65
    """

    @pytest.mark.xfail(reason="BUG: _CubeMathType has duplicate value USE_FP32_ADD=4")
    def test_unique_values(self):
        from enum import IntEnum
        class _CubeMathType(IntEnum):
            KEEP_DTYPE = 0
            ALLOW_FP32_DOWN_PRECISION = 1
            USE_FP16 = 2
            USE_HF32 = 3
            FORCE_GRP_ACC_FOR_FP32 = 4
            USE_FP32_ADD = 4  # BUG: should be 5

        values = set()
        for name, member in _CubeMathType.__members__.items():
            assert member.value not in values, (
                f"Duplicate value {member.value} for {name}"
            )
            values.add(member.value)

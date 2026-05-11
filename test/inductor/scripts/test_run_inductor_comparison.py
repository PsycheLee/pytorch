"""
Unit tests for the comparison harness helpers.

Tests pure functions and the new load_previous_results() and
generate_standalone_report() functions. Runs standalone -- no torch_npu needed.
"""

import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Import functions directly from the harness script -- no torch_npu required.
# Add the scripts directory to sys.path so we can import the sibling module.
_scripts_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(_scripts_dir))

from run_inductor_comparison import (
    _aggregate_junit_xml,
    _classify_status,
    _parse_junit_status,
    _sanitize_test_name,
    _worker_run_tests,
    DEBUG_DIR,
    generate_standalone_report,
    load_previous_results,
    run_single_test,
    worker_debug_dir,
)

# ── _classify_status() ───────────────────────────────────────────────────────


class TestClassifyStatus:
    """Test all status combinations for _classify_status()."""

    # -- Both passed --
    def test_both_passed(self):
        assert _classify_status("passed", "passed") == "OK"

    # -- Old passed, new fails --
    def test_regression_failed(self):
        assert _classify_status("passed", "failed") == "REGRESSION"

    def test_regression_error(self):
        assert _classify_status("passed", "error") == "REGRESSION"

    # -- Old passed, new times out --
    def test_timeout_new(self):
        assert _classify_status("passed", "timeout") == "TIMEOUT_NEW"

    # -- Old passed, new skipped --
    def test_skipped_new(self):
        assert _classify_status("passed", "skipped") == "SKIPPED_NEW"

    # -- Old failed, new passed --
    def test_improved_from_failed(self):
        assert _classify_status("failed", "passed") == "IMPROVED"

    def test_improved_from_error(self):
        assert _classify_status("error", "passed") == "IMPROVED"

    # -- Old timeout, new passed --
    def test_timeout_old(self):
        assert _classify_status("timeout", "passed") == "TIMEOUT_OLD"

    # -- Old skipped, new passed --
    def test_skipped_old(self):
        assert _classify_status("skipped", "passed") == "SKIPPED_OLD"

    # -- Both failed --
    def test_both_failed(self):
        assert _classify_status("failed", "failed") == "BOTH_FAILED"

    def test_both_error(self):
        assert _classify_status("error", "error") == "BOTH_FAILED"

    def test_failed_and_error(self):
        assert _classify_status("failed", "error") == "BOTH_FAILED"

    def test_error_and_failed(self):
        assert _classify_status("error", "failed") == "BOTH_FAILED"

    # -- Both timeout --
    def test_both_timeout(self):
        assert _classify_status("timeout", "timeout") == "BOTH_TIMEOUT"

    # -- Old skipped, new is not passed --
    def test_skipped_old_failed(self):
        assert _classify_status("skipped", "failed") == "SKIPPED_OLD"

    def test_skipped_old_timeout(self):
        assert _classify_status("skipped", "timeout") == "SKIPPED_OLD"

    def test_skipped_old_skipped(self):
        assert _classify_status("skipped", "skipped") == "SKIPPED_OLD"

    # -- New skipped, old is not passed --
    def test_skipped_new_failed(self):
        assert _classify_status("failed", "skipped") == "SKIPPED_NEW"

    def test_skipped_new_timeout(self):
        assert _classify_status("timeout", "skipped") == "SKIPPED_NEW"

    # -- Mixed / fallback --
    def test_mixed_timeout_and_failed(self):
        assert _classify_status("timeout", "failed") == "MISMATCH"

    def test_mixed_timeout_and_error(self):
        assert _classify_status("error", "timeout") == "MISMATCH"

    # -- Unknown status falls through to MISMATCH --
    def test_unknown_status(self):
        assert _classify_status("unknown", "unknown") == "MISMATCH"


# ── _sanitize_test_name() ────────────────────────────────────────────────────


class TestSanitizeTestName:
    """Test _sanitize_test_name() string transformation."""

    def test_simple_name(self):
        assert _sanitize_test_name("test/inductor/test_torchinductor.py::TestSuite::test_add") == "test_add"

    def test_with_brackets(self):
        assert _sanitize_test_name(
            "test/inductor/test_torchinductor.py::TestSuite::test_add[foo-bar]"
        ) == "test_add_foo_bar"

    def test_with_parens(self):
        assert _sanitize_test_name(
            "test/inductor/test_torchinductor.py::TestSuite::test_func(param1)"
        ) == "test_func_param1"

    def test_with_angle_brackets(self):
        assert _sanitize_test_name(
            "test/inductor/test_torchinductor.py::TestSuite::test_lt<int>"
        ) == "test_lt_int"

    def test_multiple_special_chars(self):
        assert _sanitize_test_name(
            "test/inductor/test_torchinductor.py::TestSuite::test_x[a-b](c<d>)"
        ) == "test_x_a_b_c_d"

    def test_underscores_collapsed(self):
        assert _sanitize_test_name(
            "test/inductor/test_torchinductor.py::TestSuite::test___double___under"
        ) == "test_double_under"

    def test_leading_trailing_underscores_stripped(self):
        assert _sanitize_test_name(
            "test/inductor/test_torchinductor.py::TestSuite::test_[foo]"
        ) == "test_foo"

    def test_only_special_chars(self):
        assert _sanitize_test_name(
            "test/inductor/test_torchinductor.py::TestSuite::test_[]()"
        ) == "test"

    def test_no_path_prefix(self):
        assert _sanitize_test_name("test_conv2d") == "test_conv2d"


# ── _parse_junit_status() ────────────────────────────────────────────────────


_JUNIT_PASSED = textwrap.dedent("""\
    <?xml version="1.0" encoding="utf-8"?>
    <testsuite>
        <testcase name="test_foo" time="0.5"/>
    </testsuite>
""")

_JUNIT_FAILED = textwrap.dedent("""\
    <?xml version="1.0" encoding="utf-8"?>
    <testsuite>
        <testcase name="test_foo" time="0.5">
            <failure message="assertion failed">traceback</failure>
        </testcase>
    </testsuite>
""")

_JUNIT_ERROR = textwrap.dedent("""\
    <?xml version="1.0" encoding="utf-8"?>
    <testsuite>
        <testcase name="test_foo" time="0.5">
            <error message="unexpected error">traceback</error>
        </testcase>
    </testsuite>
""")

_JUNIT_SKIPPED = textwrap.dedent("""\
    <?xml version="1.0" encoding="utf-8"?>
    <testsuite>
        <testcase name="test_foo" time="0.0">
            <skipped message="skipped">reason</skipped>
        </testcase>
    </testsuite>
""")


class TestParseJunitStatus:
    """Test _parse_junit_status() with temp XML files."""

    def test_passed(self, tmp_path):
        xml_file = tmp_path / "result.xml"
        xml_file.write_text(_JUNIT_PASSED)
        assert _parse_junit_status(str(xml_file)) == "passed"

    def test_failed(self, tmp_path):
        xml_file = tmp_path / "result.xml"
        xml_file.write_text(_JUNIT_FAILED)
        assert _parse_junit_status(str(xml_file)) == "failed"

    def test_error(self, tmp_path):
        xml_file = tmp_path / "result.xml"
        xml_file.write_text(_JUNIT_ERROR)
        assert _parse_junit_status(str(xml_file)) == "failed"

    def test_skipped(self, tmp_path):
        xml_file = tmp_path / "result.xml"
        xml_file.write_text(_JUNIT_SKIPPED)
        assert _parse_junit_status(str(xml_file)) == "skipped"

    def test_file_not_found(self, tmp_path):
        assert _parse_junit_status(str(tmp_path / "nonexistent.xml")) == "error"

    def test_invalid_xml(self, tmp_path):
        xml_file = tmp_path / "result.xml"
        xml_file.write_text("this is not xml&lt;&lt;")
        assert _parse_junit_status(str(xml_file)) == "error"

    def test_empty_xml(self, tmp_path):
        xml_file = tmp_path / "result.xml"
        xml_file.write_text("")
        assert _parse_junit_status(str(xml_file)) == "error"

    def test_no_testcase(self, tmp_path):
        xml_file = tmp_path / "result.xml"
        xml_file.write_text("<testsuite/>")
        assert _parse_junit_status(str(xml_file)) == "error"


# ── _aggregate_junit_xml() ───────────────────────────────────────────────────


class TestAggregateJunitXml:
    """Test _aggregate_junit_xml() produces valid JUnit XML."""

    def _sample_results(self):
        return {
            "path/to/test.py::TestA::test_add": {"status": "passed", "elapsed": 0.5},
            "path/to/test.py::TestA::test_sub": {"status": "failed", "elapsed": 1.2},
            "path/to/test.py::TestA::test_mul": {"status": "skipped", "elapsed": 0.0},
            "path/to/test.py::TestA::test_div": {"status": "timeout", "elapsed": 300.0},
        }

    def test_produces_valid_xml(self, tmp_path):
        out = tmp_path / "results.xml"
        _aggregate_junit_xml(self._sample_results(), out)
        tree = ET.parse(str(out))
        root = tree.getroot()
        assert root.tag == "testsuite"
        assert len(root.findall("testcase")) == 4

    def test_passed_has_no_child(self, tmp_path):
        out = tmp_path / "results.xml"
        _aggregate_junit_xml(self._sample_results(), out)
        tree = ET.parse(str(out))
        tc = tree.getroot().find('.//testcase[@name="path/to/test.py::TestA::test_add"]')
        assert tc is not None
        assert tc.find("failure") is None
        assert tc.find("skipped") is None
        assert tc.find("error") is None

    def test_failed_has_failure(self, tmp_path):
        out = tmp_path / "results.xml"
        _aggregate_junit_xml(self._sample_results(), out)
        tree = ET.parse(str(out))
        tc = tree.getroot().find('.//testcase[@name="path/to/test.py::TestA::test_sub"]')
        assert tc.find("failure") is not None

    def test_skipped_has_skipped(self, tmp_path):
        out = tmp_path / "results.xml"
        _aggregate_junit_xml(self._sample_results(), out)
        tree = ET.parse(str(out))
        tc = tree.getroot().find('.//testcase[@name="path/to/test.py::TestA::test_mul"]')
        assert tc.find("skipped") is not None

    def test_timeout_has_error(self, tmp_path):
        out = tmp_path / "results.xml"
        _aggregate_junit_xml(self._sample_results(), out)
        tree = ET.parse(str(out))
        tc = tree.getroot().find('.//testcase[@name="path/to/test.py::TestA::test_div"]')
        assert tc.find("error") is not None

    def test_time_attribute(self, tmp_path):
        out = tmp_path / "results.xml"
        _aggregate_junit_xml(self._sample_results(), out)
        tree = ET.parse(str(out))
        tc = tree.getroot().find('.//testcase[@name="path/to/test.py::TestA::test_add"]')
        assert tc.get("time") == "0.5"

    def test_empty_results(self, tmp_path):
        out = tmp_path / "results.xml"
        _aggregate_junit_xml({}, out)
        tree = ET.parse(str(out))
        assert len(tree.getroot().findall("testcase")) == 0


# ── load_previous_results() ──────────────────────────────────────────────────


def _make_results_xml(tmp_path, backend_key, test_cases):
    """Create a results.xml file at compare_dir/<backend_label>/results.xml."""
    backend_label = {"old": "old_backend", "new": "new_backend"}[backend_key]
    backend_dir = tmp_path / backend_label
    backend_dir.mkdir(parents=True)
    root = ET.Element("testsuite")
    for name, status, elapsed in test_cases:
        tc = ET.SubElement(root, "testcase", name=name, time=str(elapsed))
        if status == "failed":
            ET.SubElement(tc, "failure", message="Test failed")
        elif status == "timeout":
            ET.SubElement(tc, "error", message="Timed out")
        elif status == "skipped":
            ET.SubElement(tc, "skipped")
    tree = ET.ElementTree(root)
    tree.write(str(backend_dir / "results.xml"), encoding="unicode", xml_declaration=True)


class TestLoadPreviousResults:
    """Test load_previous_results() with temp XML files."""

    def test_loads_old_backend(self, tmp_path):
        _make_results_xml(tmp_path, "old", [
            ("test_a", "passed", 0.5),
            ("test_b", "failed", 1.0),
            ("test_c", "skipped", 0.0),
        ])
        results = load_previous_results(str(tmp_path), "old")
        assert len(results) == 3
        assert results["test_a"] == {"status": "passed", "elapsed": 0.5}
        assert results["test_b"] == {"status": "failed", "elapsed": 1.0}
        assert results["test_c"] == {"status": "skipped", "elapsed": 0.0}

    def test_loads_new_backend(self, tmp_path):
        _make_results_xml(tmp_path, "new", [
            ("test_x", "passed", 0.3),
            ("test_y", "timeout", 300.0),
        ])
        results = load_previous_results(str(tmp_path), "new")
        assert len(results) == 2
        assert results["test_x"] == {"status": "passed", "elapsed": 0.3}
        assert results["test_y"] == {"status": "timeout", "elapsed": 300.0}

    def test_returns_empty_when_file_missing(self, tmp_path, capsys):
        result = load_previous_results(str(tmp_path), "old")
        assert result == {}
        captured = capsys.readouterr()
        assert "Warning" in captured.out

    def test_returns_empty_when_dir_missing(self, tmp_path, capsys):
        result = load_previous_results(str(tmp_path / "nonexistent"), "old")
        assert result == {}
        captured = capsys.readouterr()
        assert "Warning" in captured.out

    def test_elapsed_rounding(self, tmp_path):
        _make_results_xml(tmp_path, "old", [
            ("test_r", "passed", 1.234567),
        ])
        results = load_previous_results(str(tmp_path), "old")
        assert results["test_r"]["elapsed"] == pytest.approx(1.23)


# ── generate_standalone_report() ─────────────────────────────────────────────


class TestGenerateStandaloneReport:
    """Test generate_standalone_report() produces correct output."""

    def _sample_results(self):
        return {
            "test_a.py::TestA::test_add": {"status": "passed", "elapsed": 0.5},
            "test_a.py::TestA::test_sub": {"status": "failed", "elapsed": 1.2},
            "test_b.py::TestB::test_mul": {"status": "timeout", "elapsed": 300.0},
            "test_c.py::TestC::test_div": {"status": "skipped", "elapsed": 0.0},
        }

    def test_generates_report_file(self, tmp_path):
        results = self._sample_results()
        report = generate_standalone_report(results, tmp_path)
        report_path = tmp_path / "comparison_report.txt"
        assert report_path.exists()
        assert report_path.read_text() == report

    def test_report_contains_header(self, tmp_path):
        report = generate_standalone_report(self._sample_results(), tmp_path)
        assert "Standalone Report" in report
        assert "Test" in report
        assert "Status" in report
        assert "Elapsed" in report

    def test_report_contains_summary(self, tmp_path):
        report = generate_standalone_report(self._sample_results(), tmp_path)
        assert "Total tests:      4" in report
        assert "passed:           1" in report
        assert "failed:           1" in report
        assert "timeout:          1" in report
        assert "skipped:          1" in report
        assert "error:            0" in report

    def test_report_with_backend_label(self, tmp_path):
        report = generate_standalone_report(self._sample_results(), tmp_path, "new")
        assert "new_backend" in report
        assert "TORCHINDUCTOR_NPU_BACKEND=new" in report

    def test_report_without_backend_label(self, tmp_path):
        report = generate_standalone_report(self._sample_results(), tmp_path)
        assert "Backend:" not in report

    def test_report_contains_all_tests(self, tmp_path):
        report = generate_standalone_report(self._sample_results(), tmp_path)
        assert "test_add" in report
        assert "test_sub" in report
        assert "test_mul" in report
        assert "test_div" in report

    def test_empty_results(self, tmp_path):
        report = generate_standalone_report({}, tmp_path)
        assert "Total tests:      0" in report
        assert "passed:           0" in report

    def test_prints_to_stdout(self, tmp_path, capsys):
        generate_standalone_report(self._sample_results(), tmp_path)
        captured = capsys.readouterr()
        assert "Standalone Report" in captured.out


# ── worker_debug_dir() ───────────────────────────────────────────────────────


class TestWorkerDebugDir:
    """Test worker_debug_dir() returns correct paths."""

    def test_worker_0(self):
        assert worker_debug_dir(0) == DEBUG_DIR.parent / "torch_compile_debug_worker_0"

    def test_worker_1(self):
        assert worker_debug_dir(1) == DEBUG_DIR.parent / "torch_compile_debug_worker_1"

    def test_worker_3(self):
        assert worker_debug_dir(3) == DEBUG_DIR.parent / "torch_compile_debug_worker_3"


# ── TimeoutExpired handling ──────────────────────────────────────────────────


class TestTimeoutExpiredHandling:
    """Test that subprocess.TimeoutExpired is handled correctly via Popen."""

    def _make_worker_args(self):
        return (0, 0, ["fake::test_foo"], "new", 5, "/tmp/_fake_junit")

    def test_worker_run_tests_handles_timeout_expired(self):
        """_worker_run_tests should kill the process group on timeout."""
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.communicate.side_effect = subprocess.TimeoutExpired(
            cmd="pytest", timeout=35
        )
        mock_proc.stdout.read.return_value = b""
        mock_proc.stderr.read.return_value = b"timeout"
        mock_proc.wait.return_value = -9
        with patch("run_inductor_comparison.subprocess.Popen", return_value=mock_proc), \
             patch("run_inductor_comparison.os.getpgid", return_value=12345), \
             patch("run_inductor_comparison.os.killpg") as mock_killpg, \
             patch("run_inductor_comparison._build_env", return_value={}), \
             patch("run_inductor_comparison.clear_debug_dir"):
            results = _worker_run_tests(self._make_worker_args())
        assert "fake::test_foo" in results
        assert results["fake::test_foo"]["status"] == "timeout"
        mock_killpg.assert_called_once()

    def test_run_single_test_handles_timeout_expired(self):
        """run_single_test should decode stdout/stderr on timeout."""
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.communicate.side_effect = subprocess.TimeoutExpired(
            cmd="pytest", timeout=35
        )
        mock_proc.stdout.read.return_value = b"stdout data"
        mock_proc.stderr.read.return_value = b"stderr data"
        mock_proc.wait.return_value = -9
        with patch("run_inductor_comparison.subprocess.Popen", return_value=mock_proc), \
             patch("run_inductor_comparison.os.killpg"), \
             patch("run_inductor_comparison._build_env", return_value={}), \
             patch("run_inductor_comparison.clear_debug_dir"):
            result = run_single_test("fake::test_bar", "new", 5, "/tmp/_fake_junit.xml")
        assert result["status"] == "timeout"
        assert result["stdout"] == "stdout data"
        assert result["stderr"] == "stderr data"

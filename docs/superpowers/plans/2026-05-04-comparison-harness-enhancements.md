# Comparison Harness Enhancements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add multiple `-k` pattern filtering, single-backend mode, exact test node IDs, and diff-against-previous-run to the inductor comparison harness.

**Architecture:** Additive changes to `test/inductor/scripts/run_inductor_comparison.py` — new CLI args, modified `collect_tests()`, guarded execution flow in `main()`, a new JUnit XML parser for previous runs, and a standalone report variant.

**Tech Stack:** Python 3.11, `argparse`, `xml.etree.ElementTree`, `subprocess`

**Files Modified:**
- `test/inductor/scripts/run_inductor_comparison.py` — all feature changes

**Files Created:**
- `test/inductor/scripts/test_run_inductor_comparison.py` — unit tests for pure/mockable helpers

---

### Task 1: Add New CLI Arguments

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py:51-71` (`parse_args()`)

**Changes to `parse_args()`:**

- [ ] **Step 1: Replace the `parse_args()` function body**

Replace lines 51-71 with:

```python
def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare old vs new NPU inductor backend test results"
    )
    parser.add_argument(
        "-k", "--test",
        action="append",
        metavar="PATTERN",
        help="pytest -k pattern to filter tests (can be specified multiple times; combined with OR logic)",
    )
    parser.add_argument(
        "--test-path",
        action="append",
        metavar="NODE_ID",
        help="Exact pytest node ID to run (e.g. test_torchinductor.py::TestNew::test_conv2d; can be specified multiple times)",
    )
    parser.add_argument(
        "--backend",
        choices=["old", "new"],
        default=None,
        help="Run only the specified backend (skips the other; use with --compare-with for diffing)",
    )
    parser.add_argument(
        "--compare-with",
        metavar="DIR",
        default=None,
        help="Path to a previous run's output directory; compare single-backend results against it (requires --backend)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory (default: ./comparison_results_<timestamp>/)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-test timeout in seconds (default: 300)",
    )
    args = parser.parse_args()
    # Validation
    if args.compare_with and not args.backend:
        parser.error("--compare-with requires --backend")
    if args.compare_with and not Path(args.compare_with).is_dir():
        parser.error(f"--compare-with path is not a directory: {args.compare_with}")
    return args
```

Key changes:
- `--test`/`-k` now uses `action="append"` → returns a list of patterns
- New `--test-path` with `action="append"` for exact node IDs
- New `--backend` with choices `["old", "new"]`, default `None` (means run both)
- New `--compare-with` with validation
- Validation: `--compare-with` requires `--backend`; `--compare-with` path must be a directory

- [ ] **Step 2: Verify the script parses new args correctly**

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py --help
```

Expected: `--help` output shows `-k/--test`, `--test-path`, `--backend`, `--compare-with`

- [ ] **Step 3: Verify validation rejects bad combos**

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py --compare-with /tmp/foo
```

Expected: `error: --compare-with requires --backend`

- [ ] **Step 4: Commit**

```bash
git add test/inductor/scripts/run_inductor_comparison.py
git commit -m "add --backend, --compare-with, --test-path CLI args to comparison harness"
```

---

### Task 2: Multi-Pattern Test Collection & Exact Node IDs

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py:74-104` (`collect_tests()`)

- [ ] **Step 1: Replace `collect_tests()` to support multiple patterns and node IDs**

Replace the function at lines 74-104 with:

```python
def collect_tests(test_file, patterns=None, test_paths=None):
    """Collect test IDs using pytest --collect-only.

    Args:
        test_file: Path to the test file.
        patterns: List of pytest -k patterns (combined with OR logic).
        test_paths: List of exact pytest node IDs to run directly.
    """
    test_file_abs = str(test_file.resolve())

    if test_paths:
        # Exact node IDs — collect by passing them directly to pytest
        collected = []
        for tp in test_paths:
            # Make absolute if not already
            parts = tp.split("::")
            if not Path(parts[0]).is_absolute():
                parts[0] = test_file_abs
                tp = "::".join(parts)
            collected.append(tp)
        return collected

    cmd = [_DEFAULT_PYTHON, "-m", "pytest", "--collect-only", "-q", test_file_abs]
    if patterns:
        combined = " or ".join(f"({p})" for p in patterns)
        cmd.extend(["-k", combined])

    env = _build_env()
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd="/tmp",
        check=True,
        env=env,
    )
    test_ids = []
    for line in result.stdout.strip().split("\n"):
        match = re.match(r"^(.+::.+)$", line.strip())
        if match:
            test_id = match.group(1)
            parts = test_id.split("::")
            if not Path(parts[0]).is_absolute():
                parts[0] = test_file_abs
                test_id = "::".join(parts)
            test_ids.append(test_id)
    test_ids = [t for t in test_ids if "::" in t]
    return test_ids
```

Key changes:
- `patterns` parameter (list) instead of single `pattern` string
- `test_paths` parameter for exact node IDs
- When `test_paths` is given, return them directly (no pytest collection)
- When multiple patterns given, combine as `"(pat1) or (pat2)"`
- Single pattern with no list wraps naturally

- [ ] **Step 2: Update `main()` call to `collect_tests()` (Task 3 will do this)**

Note: The `main()` call site needs updating — deferred to Task 3.

- [ ] **Step 3: Commit**

```bash
git add test/inductor/scripts/run_inductor_comparison.py
git commit -m "support multiple -k patterns and exact node IDs in test collection"
```

---

### Task 3: Single-Backend Execution Flow & Previous Result Loading

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py:192-208` (add new helper)
- Modify: `test/inductor/scripts/run_inductor_comparison.py:396-479` (`main()`)

- [ ] **Step 1: Add JUnit XML parser for loading previous results**

Add this function after `_parse_junit_status()` (around line 208):

```python
def load_previous_results(compare_dir, backend_key):
    """Load results from a previous run's JUnit XML.

    Returns a dict of test_id -> {"status": ..., "elapsed": ...}
    """
    backend_label = BACKENDS[backend_key]["label"]
    xml_path = Path(compare_dir) / backend_label / "results.xml"
    if not xml_path.exists():
        print(f"Warning: Previous results not found at {xml_path}")
        return {}

    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    results = {}
    for testcase in root.findall(".//testcase"):
        name = testcase.get("name", "")
        elapsed = float(testcase.get("time", "0"))
        if testcase.find("failure") is not None:
            status = "failed"
        elif testcase.find("error") is not None:
            status = "timeout"
        elif testcase.find("skipped") is not None:
            status = "skipped"
        else:
            status = "passed"
        results[name] = {"status": status, "elapsed": round(elapsed, 2)}
    return results
```

- [ ] **Step 2: Replace `main()` to handle all new flow paths**

Replace the entire `main()` function (lines 396-479) with:

```python
def main():
    args = parse_args()
    output_dir = Path(args.output) if args.output else Path(
        f"comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine test patterns
    patterns = args.test if args.test else []
    test_paths = args.test_path if args.test_path else []

    if patterns:
        combined_pattern = " or ".join(f"({p})" for p in patterns)
        print(f"Patterns: {combined_pattern}")
    elif test_paths:
        print(f"Test paths: {len(test_paths)} exact node IDs")
    else:
        print("Pattern: (all)")

    print(f"Timeout: {args.timeout}s")
    print(f"Output: {output_dir}")

    # Determine backends to run
    if args.backend:
        backends_to_run = [args.backend]
        print(f"Single-backend mode: {args.backend}")
    else:
        backends_to_run = ["old", "new"]

    # Collect tests
    print("\nCollecting tests...")
    test_ids = collect_tests(TEST_FILE, patterns=patterns, test_paths=test_paths)
    print(f"Collected {len(test_ids)} tests")

    # Save test list
    with open(output_dir / "test_list.txt", "w") as f:
        for tid in test_ids:
            f.write(tid + "\n")

    # Run tests for each backend
    old_results = {}
    new_results = {}

    for backend_key in backends_to_run:
        backend_label = BACKENDS[backend_key]["label"]
        print(f"\n{'='*60}")
        print(f"Running {backend_label} (TORCHINDUCTOR_NPU_BACKEND={BACKENDS[backend_key]['env']})")
        print(f"{'='*60}")

        backend_dir = output_dir / backend_label
        backend_dir.mkdir(parents=True, exist_ok=True)
        results = {}

        for i, test_id in enumerate(test_ids, 1):
            test_safe = _sanitize_test_name(test_id)
            test_name_short = test_id.split("::")[-1]
            junit_xml = backend_dir / f"_temp_junit.xml"

            print(f"  [{i}/{len(test_ids)}] {test_name_short}...", end=" ", flush=True)
            result = run_single_test(test_id, backend_key, args.timeout, junit_xml)
            status = result["status"]
            print(f"{status} ({result['elapsed']}s)")

            results[test_id] = result

            # Save log
            log_dir = backend_dir / "debug_staging" / test_safe
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "test.log", "w") as f:
                f.write("=== STDOUT ===\n")
                f.write(result["stdout"])
                f.write("\n=== STDERR ===\n")
                f.write(result["stderr"])

            # Copy debug artifacts
            copy_debug_artifacts(test_safe, backend_key, output_dir)

        # Aggregate JUnit XML
        _aggregate_junit_xml(results, backend_dir / "results.xml")

        print(f"\n{backend_label} complete.")

        if backend_key == "old":
            old_results = results
        else:
            new_results = results

    # Load previous results if --compare-with is set
    if args.compare_with:
        print(f"\nLoading previous results from: {args.compare_with}")
        # Compare current run against the SAME backend from the previous run
        # If --backend new, load previous new results into old_results slot
        # so the comparison reads as "old (previous) vs new (current)"
        if args.backend == "new":
            prev_results = load_previous_results(args.compare_with, "new")
            if not prev_results:
                # Fallback: try old backend from previous run
                prev_results = load_previous_results(args.compare_with, "old")
            old_results = prev_results
        else:
            # --backend old: compare against previous old results
            prev_results = load_previous_results(args.compare_with, "old")
            if not prev_results:
                prev_results = load_previous_results(args.compare_with, "new")
            new_results = prev_results

    # Determine comparison mode
    comparing = len(old_results) > 0 and len(new_results) > 0

    if comparing:
        # Cross-reference failures and build final artifacts
        print("\nCross-referencing failures...")
        cross_reference_failures(old_results, new_results, output_dir)

        # Clean up staging
        print("\nCleaning up staging...")
        cleanup_staging(output_dir)

        # Generate comparison report
        print("\nGenerating comparison report...")
        generate_report(old_results, new_results, output_dir)
    else:
        # Standalone report (single backend, no comparison)
        print("\nGenerating standalone report...")
        current_results = old_results if args.backend == "old" else new_results
        generate_standalone_report(current_results, output_dir)

    print(f"\nDone. All artifacts saved to: {output_dir}")
```

Key changes:
- `backends_to_run` = `[args.backend]` when `--backend` set, else `["old", "new"]`
- `collect_tests()` now receives `patterns` list and `test_paths` list
- When `--compare-with` is set, loads previous run's JUnit XML into the empty slot
- Routes to `generate_report()` (comparison) or `generate_standalone_report()` (single)

- [ ] **Step 3: Commit**

```bash
git add test/inductor/scripts/run_inductor_comparison.py
git commit -m "add single-backend mode, --compare-with, and updated main() flow to harness"
```

---

### Task 4: Standalone Report Generation

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py:332-393` (add new function after `generate_report()`)

- [ ] **Step 1: Add `generate_standalone_report()` function**

Add this function after `generate_report()` (around line 393):

```python
def generate_standalone_report(results, output_dir):
    """Generate a standalone report for single-backend runs."""
    all_test_ids = sorted(results.keys())
    rows = []
    counts = {}

    for test_id in all_test_ids:
        status = results.get(test_id, {}).get("status", "error")
        test_name = test_id.split("::")[-1]
        elapsed = results.get(test_id, {}).get("elapsed", 0)
        rows.append((test_name, status, elapsed))
        counts[status] = counts.get(status, 0) + 1

    # Build table
    lines = []
    sep = "=" * 80
    lines.append(sep)
    lines.append(" NPU Inductor Backend Report (Single Backend)")
    lines.append(f" Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(sep)
    lines.append("")

    # Header
    header = f"{'Test':<40} {'Status':<12} {'Time(s)'}"
    lines.append(header)
    lines.append("-" * 80)

    # Rows
    for test_name, status, elapsed in rows:
        short_name = test_name[:38] if len(test_name) > 38 else test_name
        lines.append(f"{short_name:<40} {status:<12} {elapsed}")

    # Summary
    lines.append("")
    lines.append(sep)
    lines.append(" Summary:")
    lines.append(f"  Total tests:      {len(all_test_ids)}")
    lines.append(f"  Passed:           {counts.get('passed', 0)}")
    lines.append(f"  Failed:           {counts.get('failed', 0)}")
    lines.append(f"  Skipped:          {counts.get('skipped', 0)}")
    lines.append(f"  Timeout:          {counts.get('timeout', 0)}")
    lines.append(f"  Error:            {counts.get('error', 0)}")
    lines.append(sep)

    report = "\n".join(lines) + "\n"

    # Save report
    report_path = output_dir / "comparison_report.txt"
    report_path.write_text(report)

    # Print to stdout
    print("\n" + report)

    return report
```

- [ ] **Step 2: Commit**

```bash
git add test/inductor/scripts/run_inductor_comparison.py
git commit -m "add standalone report generation for single-backend mode"
```

---

### Task 5: Unit Tests for Harness Helpers

**Files:**
- Create: `test/inductor/scripts/test_run_inductor_comparison.py`

Tests the pure functions and the new `load_previous_results()` and `generate_standalone_report()` functions. Runs standalone — no torch_npu needed.

- [ ] **Step 1: Write the test file**

```python
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

# Import harness functions directly
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from test.inductor.scripts.run_inductor_comparison import (
    _classify_status,
    _sanitize_test_name,
    _parse_junit_status,
    _aggregate_junit_xml,
    load_previous_results,
)

# ── _classify_status ──

def test_classify_both_pass():
    assert _classify_status("passed", "passed") == "OK"

def test_classify_regression():
    assert _classify_status("passed", "failed") == "REGRESSION"

def test_classify_regression_on_error():
    assert _classify_status("passed", "error") == "REGRESSION"

def test_classify_timeout_new():
    assert _classify_status("passed", "timeout") == "TIMEOUT_NEW"

def test_classify_skipped_new():
    assert _classify_status("passed", "skipped") == "SKIPPED_NEW"

def test_classify_improved():
    assert _classify_status("failed", "passed") == "IMPROVED"

def test_classify_timeout_old():
    assert _classify_status("timeout", "passed") == "TIMEOUT_OLD"

def test_classify_skipped_old():
    assert _classify_status("skipped", "passed") == "SKIPPED_OLD"

def test_classify_both_failed():
    assert _classify_status("failed", "failed") == "BOTH_FAILED"

def test_classify_both_failed_error():
    assert _classify_status("error", "error") == "BOTH_FAILED"

def test_classify_both_timeout():
    assert _classify_status("timeout", "timeout") == "BOTH_TIMEOUT"

def test_classify_mismatch_skipped_old():
    assert _classify_status("skipped", "failed") == "SKIPPED_OLD"

def test_classify_mismatch_skipped_new():
    assert _classify_status("failed", "skipped") == "SKIPPED_NEW"

# ── _sanitize_test_name ──

def test_sanitize_simple():
    assert _sanitize_test_name("file.py::Test::test_add") == "test_add"

def test_sanitize_with_params():
    name = _sanitize_test_name("file.py::Test::test_add[foo-bar]")
    assert "foo" in name and "bar" in name

def test_sanitize_with_special_chars():
    assert _sanitize_test_name("file.py::Test::test_foo()") == "test_foo"

def test_sanitize_nested():
    assert _sanitize_test_name("file.py::TestClass::test_method") == "test_method"

# ── _parse_junit_status ──

def _write_junit(xml_path, status):
    """Write a minimal JUnit XML with given status."""
    root = ET.Element("testsuite")
    tc = ET.SubElement(root, "testcase", name="test_foo", time="1.0")
    if status == "failed":
        ET.SubElement(tc, "failure", message="boom")
    elif status == "skipped":
        ET.SubElement(tc, "skipped")
    elif status == "error":
        ET.SubElement(tc, "error", message="crash")
    tree = ET.ElementTree(root)
    tree.write(str(xml_path), encoding="unicode", xml_declaration=True)

def test_parse_junit_passed():
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
        _write_junit(f.name, "passed")
    try:
        assert _parse_junit_status(f.name) == "passed"
    finally:
        os.unlink(f.name)

def test_parse_junit_failed():
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
        _write_junit(f.name, "failed")
    try:
        assert _parse_junit_status(f.name) == "failed"
    finally:
        os.unlink(f.name)

def test_parse_junit_skipped():
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
        _write_junit(f.name, "skipped")
    try:
        assert _parse_junit_status(f.name) == "skipped"
    finally:
        os.unlink(f.name)

def test_parse_junit_error():
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
        _write_junit(f.name, "error")
    try:
        assert _parse_junit_status(f.name) == "error"
    finally:
        os.unlink(f.name)

def test_parse_junit_missing_file():
    assert _parse_junit_status("/nonexistent/file.xml") == "error"

# ── load_previous_results ──

def test_load_previous_results_parses_xml():
    with tempfile.TemporaryDirectory() as tmpdir:
        backend_dir = Path(tmpdir) / "new_backend"
        backend_dir.mkdir()
        xml_path = backend_dir / "results.xml"
        root = ET.Element("testsuite")
        tc1 = ET.SubElement(root, "testcase", name="test_a", time="1.5")
        tc2 = ET.SubElement(root, "testcase", name="test_b", time="2.0")
        ET.SubElement(tc2, "failure", message="boom")
        tc3 = ET.SubElement(root, "testcase", name="test_c", time="0.1")
        ET.SubElement(tc3, "skipped")
        tree = ET.ElementTree(root)
        tree.write(str(xml_path), encoding="unicode", xml_declaration=True)

        results = load_previous_results(tmpdir, "new")
        assert results["test_a"]["status"] == "passed"
        assert results["test_a"]["elapsed"] == 1.5
        assert results["test_b"]["status"] == "failed"
        assert results["test_c"]["status"] == "skipped"

def test_load_previous_results_missing_dir():
    results = load_previous_results("/nonexistent/path", "old")
    assert results == {}

# ── _aggregate_junit_xml ──

def test_aggregate_junit_xml():
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
        f.close()
        results = {
            "test_a": {"status": "passed", "elapsed": 1.0},
            "test_b": {"status": "failed", "elapsed": 2.0},
            "test_c": {"status": "skipped", "elapsed": 0.5},
        }
        _aggregate_junit_xml(results, f.name)
        tree = ET.parse(f.name)
        root = tree.getroot()
        testcases = root.findall(".//testcase")
        assert len(testcases) == 3
        names = {tc.get("name") for tc in testcases}
        assert names == {"test_a", "test_b", "test_c"}
    finally:
        os.unlink(f.name)
```

- [ ] **Step 2: Run the unit tests**

Run:
```bash
cd /tmp && python -m pytest /root/torch-npu-internal/test/inductor/scripts/test_run_inductor_comparison.py -v
```

Expected: All tests pass (no torch_npu needed — these test pure functions and file I/O)

- [ ] **Step 3: Commit**

```bash
git add test/inductor/scripts/test_run_inductor_comparison.py
git commit -m "add unit tests for comparison harness pure functions"
```

---

### Task 6: Verify Script Runs & End-to-End Test

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py` (any final fixes)

- [ ] **Step 1: Verify `--help` shows all flags**

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py --help
```

Expected output includes: `-k/--test`, `--test-path`, `--backend {old,new}`, `--compare-with`, `--output`, `--timeout`

- [ ] **Step 2: Verify `--compare-with` validation**

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py --compare-with /tmp/nonexistent 2>&1
```

Expected: `error: --compare-with requires --backend`

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py --backend new --compare-with /tmp/nonexistent 2>&1
```

Expected: `error: --compare-with path is not a directory: /tmp/nonexistent`

- [ ] **Step 3: Quick smoke test — `--backend new` with a small pattern**

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py \
  --backend new \
  -k "test_add" \
  --timeout 60 \
  --output /tmp/test_harness_single
```

Expected:
- Collects tests matching "test_add"
- Runs only new backend
- Produces a standalone report
- Output directory has `new_backend/results.xml` and `comparison_report.txt`

- [ ] **Step 4: Quick smoke test — dual-backend with a small pattern**

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py \
  -k "test_add" \
  --timeout 60 \
  --output /tmp/test_harness_dual
```

Expected:
- Runs both backends
- Produces comparison report with OK/REGRESSION/IMPROVED categories
- Output directory has `old_backend/`, `new_backend/`, `comparison_report.txt`

- [ ] **Step 5: Verify `--compare-with` with a previous run**

Run:
```bash
cd /tmp && python /root/torch-npu-internal/test/inductor/scripts/run_inductor_comparison.py \
  --backend new \
  -k "test_add" \
  --timeout 60 \
  --compare-with /tmp/test_harness_dual \
  --output /tmp/test_harness_diff
```

Expected:
- Runs only new backend
- Loads previous `new_backend/results.xml` from `/tmp/test_harness_dual/`
- Produces comparison report (previous vs current)

- [ ] **Step 6: Commit any fixes**

```bash
git add test/inductor/scripts/run_inductor_comparison.py
git commit -m "fix comparison harness issues found during smoke testing"
```

---

### Task 7: Sync to venv (if needed)

**Files:**
- No source changes — file sync only

- [ ] **Step 1: Sync the modified script to the installed venv location**

The harness is run as a script (not as an installed package), so no venv sync is needed. The script path `test/inductor/scripts/run_inductor_comparison.py` is executed directly from the source tree.

If running from the venv, the script reads from the source tree path, so no sync needed.

- [ ] **Step 2: Final commit if there were any changes**

```bash
git add test/inductor/scripts/run_inductor_comparison.py
git commit -m "finalize comparison harness enhancements"
```

---

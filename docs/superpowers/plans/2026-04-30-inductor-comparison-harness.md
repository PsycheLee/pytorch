# Inductor Comparison Test Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-step. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single Python script that runs `test_torchinductor.py` tests sequentially on both old and new NPU inductor backends, collects debug artifacts for failures, and produces a comparison report.

**Architecture:** A self-contained Python script using `subprocess.run()` to launch pytest per-test with `start_new_session=True`. Parses pytest JUnit XML output for structured results. Stages debug artifacts per test, then cross-references to build a final failure directory.

**Tech Stack:** Python 3.11, subprocess, argparse, xml.etree.ElementTree, shutil, pathlib

---

### Task 1: Create script skeleton with argument parsing

**Files:**
- Create: `test/inductor/scripts/run_inductor_comparison.py`
- Create: `test/inductor/scripts/__init__.py` (empty)

**Context:** The script is pure Python, no C++ changes. After creating it, sync to the venv at `/root/inductor/torch-npu-test-venv/lib/python3.11/site-packages/torch_npu/test/inductor/scripts/` (or just run directly from source — tests run from `/tmp`).

- [ ] **Step 1: Create the directory and __init__.py**

```bash
mkdir -p /root/torch-npu-internal/test/inductor/scripts
touch /root/torch-npu-internal/test/inductor/scripts/__init__.py
```

- [ ] **Step 2: Write the script skeleton**

Create `test/inductor/scripts/run_inductor_comparison.py` with:

```python
#!/usr/bin/env python
"""
Comparison test harness for old vs new NPU inductor backends.

Runs test_torchinductor.py tests sequentially on both backends,
collects debug artifacts for failures, and produces a comparison report.

Usage:
    python test/inductor/scripts/run_inductor_comparison.py [OPTIONS]
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime


# ── Constants ────────────────────────────────────────────────────────────────

BACKENDS = {
    "old": {"env": "default", "label": "old_backend"},
    "new": {"env": "new", "label": "new_backend"},
}

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEST_FILE = REPO_ROOT / "test" / "inductor" / "test_torchinductor.py"
DEBUG_DIR = Path(os.getcwd()) / "torch_compile_debug"


# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare old vs new NPU inductor backend test results"
    )
    parser.add_argument(
        "--test",
        default="",
        help="pytest -k pattern to filter tests (default: run all)",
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
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Repo root: {REPO_ROOT}")
    print(f"Test file: {TEST_FILE}")
    print(f"Pattern: {args.test or '(all)'}")
    print(f"Timeout: {args.timeout}s")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify the script runs with --help**

```bash
cd /tmp && python test/inductor/scripts/run_inductor_comparison.py --help
```

Expected: shows usage with --test, --output, --timeout options

- [ ] **Step 4: Commit**

```bash
git add test/inductor/scripts/
git commit -m "Add test harness skeleton with argument parsing"
```


### Task 2: Implement test collection

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py`

- [ ] **Step 1: Add test_collection function**

Add this function before `main()`:

```python
def collect_tests(test_file, pattern):
    """Collect test IDs using pytest --collect-only."""
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", str(test_file)]
    if pattern:
        cmd.extend(["-k", pattern])
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd="/tmp",
        check=True,
    )
    test_ids = []
    for line in result.stdout.strip().split("\n"):
        # Format: test/inductor/test_torchinductor.py::TestCase::test_add
        match = re.match(r"^(.+::.+)$", line.strip())
        if match:
            test_ids.append(match.group(1))
    # Remove summary line like "123 tests collected"
    test_ids = [t for t in test_ids if "::" in t]
    return test_ids
```

- [ ] **Step 2: Update main() to call collect_tests and save test list**

Replace the `main()` body after `parse_args()`:

```python
def main():
    args = parse_args()
    output_dir = Path(args.output) if args.output else Path(
        f"comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repo root: {REPO_ROOT}")
    print(f"Test file: {TEST_FILE}")
    print(f"Pattern: {args.test or '(all)'}")
    print(f"Timeout: {args.timeout}s")
    print(f"Output: {output_dir}")

    # Collect tests
    print("\nCollecting tests...")
    test_ids = collect_tests(TEST_FILE, args.test)
    print(f"Collected {len(test_ids)} tests")

    # Save test list
    with open(output_dir / "test_list.txt", "w") as f:
        for tid in test_ids:
            f.write(tid + "\n")
```

- [ ] **Step 3: Test collection works**

```bash
cd /tmp && python test/inductor/scripts/run_inductor_comparison.py --test "test_add" --output /tmp/test_harness_output
```

Expected: collects tests matching "test_add", creates test_list.txt

- [ ] **Step 4: Commit**

```bash
git add test/inductor/scripts/
git commit -m "Add test collection via pytest --collect-only"
```


### Task 3: Implement single test runner with subprocess isolation

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py`

- [ ] **Step 1: Add clear_debug_dir and run_single_test functions**

```python
def clear_debug_dir():
    """Remove torch_compile_debug/ to ensure fresh artifacts."""
    if DEBUG_DIR.exists():
        shutil.rmtree(DEBUG_DIR, ignore_errors=True)


def _has_pytest_timeout():
    """Check if pytest-timeout plugin is available."""
    try:
        import pytest_timeout  # noqa: F401
        return True
    except ImportError:
        return False


def run_single_test(test_id, backend_key, timeout, junit_xml_path):
    """Run a single test via pytest subprocess.
    Returns dict with: status, elapsed, stdout, stderr
    """
    backend_val = BACKENDS[backend_key]["env"]
    clear_debug_dir()

    env = os.environ.copy()
    env["TORCHINDUCTOR_NPU_BACKEND"] = backend_val
    env["TORCH_COMPILE_DEBUG"] = "1"

    cmd = [
        sys.executable, "-m", "pytest",
        f"{test_id}",
        "-v",
        "--tb=long",
    ]
    if _has_pytest_timeout():
        cmd.extend(["--timeout", str(timeout)])
    cmd.extend([f"--junit-xml={junit_xml_path}"])

    start = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd="/tmp",
            timeout=timeout + 30,
            env=env,
            start_new_session=True,
        )
        elapsed = time.time() - start
        status = _parse_junit_status(junit_xml_path)
        return {
            "status": status,
            "elapsed": round(elapsed, 2),
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    except subprocess.TimeoutExpired as e:
        elapsed = time.time() - start
        return {
            "status": "timeout",
            "elapsed": round(elapsed, 2),
            "stdout": e.stdout.decode() if e.stdout else "",
            "stderr": e.stderr.decode() if e.stderr else "",
        }
```

- [ ] **Step 2: Add _parse_junit_status helper**

```python
def _parse_junit_status(xml_path):
    """Parse JUnit XML to determine test status."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        # Check for testcases
        testcase = root.find(".//testcase")
        if testcase is None:
            return "error"
        # Check for failure/error/skipped
        if testcase.find("failure") is not None or testcase.find("error") is not None:
            return "failed"
        if testcase.find("skipped") is not None:
            return "skipped"
        return "passed"
    except ET.ParseError:
        return "error"
```

- [ ] **Step 3: Test the runner on a single test**

```bash
cd /tmp && python -c "
import sys
sys.path.insert(0, 'test/inductor/scripts')
from run_inductor_comparison import run_single_test
import tempfile
xml_path = tempfile.mktemp(suffix='.xml')
result = run_single_test('test/inductor/test_torchinductor.py::TestCase::test_add', 'old', 300, xml_path)
print(result)
"
```

Expected: returns a dict with status, elapsed, stdout, stderr

- [ ] **Step 4: Commit**

```bash
git add test/inductor/scripts/
git commit -m "Add single test runner with subprocess isolation"
```


### Task 4: Implement debug artifact collection and staging

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py`

- [ ] **Step 1: Add copy_debug_artifacts function**

```python
def copy_debug_artifacts(test_safe_name, backend_key, output_dir):
    """Copy torch_compile_debug/run_*/torchinductor/ artifacts to staging area."""
    staging_base = output_dir / BACKENDS[backend_key]["label"] / "debug_staging" / test_safe_name
    if not DEBUG_DIR.exists():
        staging_base.mkdir(parents=True, exist_ok=True)
        return

    # Find run_* directories
    for run_dir in sorted(DEBUG_DIR.glob("run_*")):
        torchinductor_dir = run_dir / "torchinductor"
        if torchinductor_dir.is_dir():
            dest = staging_base / "torchinductor"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(str(torchinductor_dir), str(dest))
            # Also copy any sibling dirs/files in run_* that are relevant
            for item in run_dir.iterdir():
                if item.name != "torchinductor" and item.is_dir():
                    sib_dest = staging_base / item.name
                    if sib_dest.exists():
                        shutil.rmtree(sib_dest)
                    shutil.copytree(str(item), str(sib_dest))
```

- [ ] **Step 2: Add _sanitize_test_name helper**

```python
def _sanitize_test_name(test_id):
    """Convert test ID to a safe directory name."""
    # e.g. test/inductor/test_torchinductor.py::TestCase::test_add[foo-bar]
    # -> test_add_foo_bar
    name = test_id.split("::")[-1]
    # Remove brackets and special chars
    name = re.sub(r"[\[\]()<>]", "_", name)
    name = re.sub(r"[_-]+", "_", name)
    return name.strip("_")
```

- [ ] **Step 3: Update main() to run all tests for both backends**

Add to `main()` after collecting tests:

```python
    # Run tests for each backend
    for backend_key in ["old", "new"]:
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
```

- [ ] **Step 4: Add _aggregate_junit_xml helper**

```python
def _aggregate_junit_xml(test_results, output_path):
    """Write a combined JUnit XML from test results dict."""
    root = ET.Element("testsuite")
    for test_id, result in test_results.items():
        tc = ET.SubElement(root, "testcase", name=test_id, time=str(result["elapsed"]))
        if result["status"] == "failed":
            ET.SubElement(tc, "failure", message="Test failed")
        elif result["status"] == "skipped":
            ET.SubElement(tc, "skipped")
        elif result["status"] == "timeout":
            ET.SubElement(tc, "error", message="Test timed out")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(str(output_path), encoding="unicode", xml_declaration=True)
```

- [ ] **Step 5: Commit**

```bash
git add test/inductor/scripts/
git commit -m "Add debug artifact collection and staging"
```


### Task 5: Cross-reference failures and build final artifacts

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py`

- [ ] **Step 1: Add cross_reference_failures function**

```python
def cross_reference_failures(old_results, new_results, output_dir):
    """Build final failure artifacts for tests that failed on either backend."""
    all_test_ids = set(old_results.keys()) | set(new_results.keys())
    failed_tests = set()

    for test_id in all_test_ids:
        old_status = old_results.get(test_id, {}).get("status", "error")
        new_status = new_results.get(test_id, {}).get("status", "error")
        if old_status != "passed" or new_status != "passed":
            failed_tests.add(test_id)

    failures_dir = output_dir / "failures"
    for test_id in failed_tests:
        test_safe = _sanitize_test_name(test_id)
        test_failure_dir = failures_dir / test_safe

        for backend_key in ["old", "new"]:
            backend_label = BACKENDS[backend_key]["label"]
            staging_path = output_dir / backend_label / "debug_staging" / test_safe
            dest_path = test_failure_dir / backend_label

            if staging_path.exists():
                shutil.copytree(str(staging_path), str(dest_path))
            else:
                dest_path.mkdir(parents=True, exist_ok=True)
                # Create a placeholder indicating no artifacts
                Path(dest_path / "NO_ARTIFACTS.txt").write_text(
                    f"No debug artifacts found for {backend_key} backend"
                )

    print(f"\nFailure artifacts saved to: {failures_dir}/")
    print(f"Total failing tests: {len(failed_tests)}")
```

- [ ] **Step 2: Add cleanup_staging function**

```python
def cleanup_staging(output_dir):
    """Remove debug_staging directories to save disk space."""
    for backend_key in ["old", "new"]:
        staging = output_dir / BACKENDS[backend_key]["label"] / "debug_staging"
        if staging.exists():
            shutil.rmtree(staging)
            print(f"Cleaned up staging for {backend_key}")
```

- [ ] **Step 3: Update main() to call cross_reference_failures and cleanup after both runs**

After both backend loops complete:

```python
    # Cross-reference failures and build final artifacts
    print("\nCross-referencing failures...")
    cross_reference_failures(old_results, new_results, output_dir)

    # Clean up staging
    print("\nCleaning up staging...")
    cleanup_staging(output_dir)
```

- [ ] **Step 4: Commit**

```bash
git add test/inductor/scripts/
git commit -m "Add failure cross-referencing and staging cleanup"
```


### Task 6: Generate comparison report

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py`

- [ ] **Step 1: Add generate_report function**

```python
def _classify_status(old_status, new_status):
    """Classify combined status for a test."""
    if old_status == "passed" and new_status == "passed":
        return "OK"
    if old_status == "passed" and new_status in ("failed", "error"):
        return "REGRESSION"
    if old_status == "passed" and new_status == "timeout":
        return "TIMEOUT_NEW"
    if old_status == "passed" and new_status == "skipped":
        return "SKIPPED_NEW"
    if old_status in ("failed", "error") and new_status == "passed":
        return "IMPROVED"
    if old_status == "timeout" and new_status == "passed":
        return "TIMEOUT_OLD"
    if old_status == "skipped" and new_status == "passed":
        return "SKIPPED_OLD"
    if old_status in ("failed", "error") and new_status in ("failed", "error"):
        return "BOTH_FAILED"
    if old_status == "timeout" and new_status == "timeout":
        return "BOTH_TIMEOUT"
    # Mixed cases
    if old_status == "skipped":
        return "SKIPPED_OLD"
    if new_status == "skipped":
        return "SKIPPED_NEW"
    return "MISMATCH"


def generate_report(old_results, new_results, output_dir):
    """Generate ASCII comparison report."""
    all_test_ids = sorted(set(old_results.keys()) | set(new_results.keys()))
    rows = []
    counts = {}

    for test_id in all_test_ids:
        old_status = old_results.get(test_id, {}).get("status", "error")
        new_status = new_results.get(test_id, {}).get("status", "error")
        combined = _classify_status(old_status, new_status)
        test_name = test_id.split("::")[-1]
        rows.append((test_name, old_status, new_status, combined))
        counts[combined] = counts.get(combined, 0) + 1

    # Build table
    lines = []
    sep = "=" * 80
    lines.append(sep)
    lines.append(" NPU Inductor Backend Comparison Report")
    lines.append(f" Old: TORCHINDUCTOR_NPU_BACKEND=default")
    lines.append(f" New: TORCHINDUCTOR_NPU_BACKEND=new")
    lines.append(f" Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(sep)
    lines.append("")

    # Header
    header = f"{'Test':<40} {'Old':<12} {'New':<12} {'Status'}"
    lines.append(header)
    lines.append("-" * 80)

    # Rows
    for test_name, old_s, new_s, combined in rows:
        short_name = test_name[:38] if len(test_name) > 38 else test_name
        lines.append(f"{short_name:<40} {old_s:<12} {new_s:<12} {combined}")

    # Summary
    lines.append("")
    lines.append(sep)
    lines.append(" Summary:")
    lines.append(f"  Total tests:      {len(all_test_ids)}")
    lines.append(f"  OK:               {counts.get('OK', 0)}")
    lines.append(f"  REGRESSION:       {counts.get('REGRESSION', 0)}")
    lines.append(f"  IMPROVED:         {counts.get('IMPROVED', 0)}")
    lines.append(f"  BOTH_FAILED:      {counts.get('BOTH_FAILED', 0)}")
    lines.append(f"  BOTH_TIMEOUT:     {counts.get('BOTH_TIMEOUT', 0)}")
    lines.append(f"  TIMEOUT_OLD:      {counts.get('TIMEOUT_OLD', 0)}")
    lines.append(f"  TIMEOUT_NEW:      {counts.get('TIMEOUT_NEW', 0)}")
    lines.append(f"  SKIPPED_OLD:      {counts.get('SKIPPED_OLD', 0)}")
    lines.append(f"  SKIPPED_NEW:      {counts.get('SKIPPED_NEW', 0)}")
    lines.append(f"  MISMATCH:         {counts.get('MISMATCH', 0)}")
    lines.append(sep)

    report = "\n".join(lines) + "\n"

    # Save report
    report_path = output_dir / "comparison_report.txt"
    report_path.write_text(report)

    # Print to stdout
    print("\n" + report)

    return report
```

- [ ] **Step 2: Update main() to call generate_report at the end**

```python
    # Generate report
    print("\nGenerating comparison report...")
    generate_report(old_results, new_results, output_dir)
    print(f"\nDone. All artifacts saved to: {output_dir}")
```

- [ ] **Step 3: Quick test — run with a single test pattern**

```bash
cd /tmp && python test/inductor/scripts/run_inductor_comparison.py --test "test_bool" --output /tmp/test_report_output
```

Expected: runs test_bool on both backends, produces a report

- [ ] **Step 4: Commit**

```bash
git add test/inductor/scripts/
git commit -m "Add ASCII comparison report generation"
```


### Task 7: Final integration test and polish

**Files:**
- Modify: `test/inductor/scripts/run_inductor_comparison.py`

- [ ] **Step 1: Make the script executable**

```bash
chmod +x test/inductor/scripts/run_inductor_comparison.py
```

- [ ] **Step 2: Install pytest-timeout if not available**

Since `pytest-timeout` was not installed in the venv, install it:

```bash
/root/inductor/torch-npu-test-venv/bin/pip install pytest-timeout
```

If installation is not possible, the script already handles the fallback via `subprocess.TimeoutExpired` — the `_has_pytest_timeout()` guard in Task 3 skips the `--timeout` flag and relies on subprocess-level timeout.

- [ ] **Step 3: Run a full integration test with a small test set**

```bash
cd /tmp && python test/inductor/scripts/run_inductor_comparison.py --test "test_add" --output /tmp/integration_test_output
```

Expected:
- Creates output directory with test_list.txt
- Runs all matching tests on old and new backends
- Produces comparison_report.txt
- If any test fails, creates failures/ directory with both backends' artifacts

- [ ] **Step 4: Verify output structure matches spec**

```bash
ls -la /tmp/integration_test_output/
ls -la /tmp/integration_test_output/old_backend/
ls -la /tmp/integration_test_output/new_backend/
cat /tmp/integration_test_output/comparison_report.txt
```

- [ ] **Step 5: Final commit**

```bash
git add test/inductor/scripts/
git commit -m "Polish test harness: pytest-timeout fallback, executable flag"
```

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


if __name__ == "__main__":
    main()

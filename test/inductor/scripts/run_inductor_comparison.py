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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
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

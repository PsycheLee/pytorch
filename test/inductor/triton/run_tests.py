#!/usr/bin/env python3
"""
Run Triton kernel unit tests from the source repo.

This script fixes sys.path before importing torch so that the venv's
installed torch_npu (with compiled _C) takes priority over the source
repo's torch_npu (no compiled _C). It also prevents the test directory
"triton/" from shadowing the pip-installed triton package.

Usage:
    python test/inductor/triton/run_tests.py              # run all tests
    python test/inductor/triton/run_tests.py -k test_name  # filter tests
    python test/inductor/triton/run_tests.py -v            # verbose
"""

import sys
import os

# Fix sys.path BEFORE importing torch
# Remove the source repo root from sys.path so that pytest doesn't
# pick up the source repo's torch_npu (which lacks compiled _C).
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path = [p for p in sys.path if not p.startswith(repo_root + '/') and p != '']

# Ensure venv site-packages is in path
venv_site = os.path.join(os.path.dirname(sys.executable), 'lib', 'python3.11', 'site-packages')
if os.path.exists(venv_site) and venv_site not in sys.path:
    sys.path.insert(0, venv_site)

# Disable torch's auto-loading of device backends so our path fix takes effect.
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'

import pytest

# Resolve the test directory (always use the source repo copy)
test_dir = os.path.join(repo_root, 'test', 'inductor', 'triton')

if __name__ == '__main__':
    sys.exit(pytest.main([test_dir, '-v', '--tb=short', '--timeout=120'] + sys.argv[1:]))

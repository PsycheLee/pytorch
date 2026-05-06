"""Pytest fixtures for NPU Triton kernel tests."""

import sys
import os

# Ensure the venv's installed torch_npu (with compiled _C) takes priority
# over the source repo's torch_npu (no compiled _C).
_src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
# Remove source repo paths that would shadow the installed package
sys.path = [p for p in sys.path if not p.startswith(_src_root + '/') and p != '']

# Add venv site-packages if not present
_venv_site = os.path.join(os.path.dirname(sys.executable), 'lib', 'python3.11', 'site-packages')
if os.path.exists(_venv_site) and _venv_site not in sys.path:
    sys.path.insert(0, _venv_site)

import pytest
import torch


@pytest.fixture
def device():
    """Return NPU device."""
    return torch.device("npu")


@pytest.fixture(autouse=True)
def set_seed():
    """Set deterministic seed before each test."""
    torch.manual_seed(42)

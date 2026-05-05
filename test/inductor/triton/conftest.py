"""Pytest fixtures for NPU Triton kernel tests."""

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

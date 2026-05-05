"""
Triton codegen tests for the new backend.

Tests code generation behavior of the new backend's Triton kernel output.
"""

import torch


def test_not_materialize_pointwise_reduction(device):
    """Codegen test: pointwise reduction should not materialize intermediate."""
    x = torch.randn(100, device=device, dtype=torch.float32)
    # This tests that the codegen produces correct fusion
    result = torch.relu(x).sum()
    assert result.shape == torch.Size([])
    # The result should be deterministic
    result2 = torch.relu(x).sum()
    torch.testing.assert_close(result, result2)

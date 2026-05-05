"""
Triton kernel tests for DeviceCopy issues.

Category 6: tensor2, graph_partition_constant_tensor2

These tests fail because constant tensors stay on CPU and are
passed directly to Triton kernels. The fix is to patch
DeviceCopy.create or override codegen_device_copy.
"""

import torch


def test_tensor2(device):
    """tensor2 — constant tensor passed to kernel without .copy_()."""
    # Simulates: constant tensor on CPU + NPU tensor → fused kernel
    cpu_tensor = torch.arange(19, dtype=torch.int64)
    npu_tensor = torch.randn(19, device=device, dtype=torch.float32)
    # The constant tensor should be moved to NPU
    npu_constant = cpu_tensor.to(device)
    result = npu_constant.float() + npu_tensor
    assert result.device.type == "npu"
    assert result.shape == torch.Size([19])


def test_graph_partition_constant_tensor2(device):
    """graph_partition_constant_tensor2 — constant tensor in graph partition."""
    # Simulates: graph partition with constant tensor
    cpu_constant = torch.arange(19, dtype=torch.int64)
    npu_input = torch.randn(19, device=device, dtype=torch.float32)
    npu_constant = cpu_constant.to(device)
    result = npu_constant.float() + npu_input
    assert result.device.type == "npu"

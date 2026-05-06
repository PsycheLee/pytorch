"""
Triton kernel tests for DeviceCopy issues.

Category 6: tensor2, graph_partition_constant_tensor2

These tests fail because constant tensors stay on CPU and are
passed directly to Triton kernels. The new backend doesn't patch
DeviceCopy.create to detect when a constant tensor needs to be
moved to NPU before the kernel launch.

The resulting error is:
    ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)

The old backend patches `ir.DeviceCopy.create` to generate an
explicit .copy_() call before the Triton kernel launch.
"""

import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def triton_poi_fused_add_0(
    in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr,
):
    """Pointwise add kernel — simulates constant tensor + NPU tensor."""
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)


@pytest.mark.xfail(
    reason="Constant tensor stays on CPU, passed to Triton kernel without .copy_() — "
           "ValueError: Pointer argument cannot be accessed from Triton (cpu tensor?)",
    raises=ValueError,
)
def test_tensor2(device):
    """tensor2 — constant tensor passed to kernel without .copy_().

    Simulates: constant tensor on CPU + NPU tensor → fused kernel.
    The constant tensor should be moved to NPU before the kernel.
    Without the DeviceCopy.create patch, the CPU tensor pointer
    is passed directly to the kernel, causing a ValueError.
    """
    cpu_tensor = torch.arange(19, dtype=torch.int64)
    npu_tensor = torch.randn(19, device=device, dtype=torch.float32)

    # This reproduces the bug: CPU tensor pointer passed directly
    out = torch.empty(19, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_add_0[grid](cpu_tensor.float(), npu_tensor, out, 19, 19)


@pytest.mark.xfail(
    reason="Constant tensor in graph partition stays on CPU, "
           "ValueError: Pointer argument cannot be accessed from Triton (cpu tensor?)",
    raises=ValueError,
)
def test_graph_partition_constant_tensor2(device):
    """graph_partition_constant_tensor2 — constant tensor in graph partition.

    Same root cause: graph partition with constant tensor on CPU
    passed directly to Triton kernel without device copy.
    """
    cpu_constant = torch.arange(19, dtype=torch.int64)
    npu_input = torch.randn(19, device=device, dtype=torch.float32)

    # Reproduces the bug: CPU tensor pointer passed directly
    out = torch.empty(19, device=device, dtype=torch.float32)
    grid = (1,)
    triton_poi_fused_add_0[grid](cpu_constant.float(), npu_input, out, 19, 19)

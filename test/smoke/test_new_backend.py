#!/usr/bin/env python
"""
Smoke test for new NPU inductor backend.

Test that the compiled version produces the same result as eager mode.

Usage:
    TORCHINDUCTOR_NPU_BACKEND=new python test_new_backend.py
"""

import os
# os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'new'

# Remove local directory from sys.path to use installed torch_npu
import sys
sys.path = [p for p in sys.path if 'torch-npu-new' not in p]

import torch
import torch.nn as nn

# torch_npu should be auto-loaded by PyTorch when torch is imported
# (via the entry point 'torch.backends' group in setup.py)
# Verify torch_npu was loaded
assert hasattr(torch, 'npu'), "torch_npu should be auto-loaded by torch"
assert torch.npu.is_available(), "NPU device should be available"

# Verify the new backend is registered
from torch_npu._inductor_new import get_backend_name
backend = get_backend_name("npu")
print(f"Registered backend: {backend}")
assert backend == "new", f"Expected 'new' backend, got '{backend}'"

# Disable debug mode to avoid assertion errors
import torch._inductor.config as config
config.debug = False

def fn(a):
    return (a / (torch.abs(a) + 1),)

def main():
    print("=" * 60)
    print("NPU Inductor Backend - Smoke Test")
    print("=" * 60)

    # Check NPU device availability
    if not torch.npu.is_available():
        print("ERROR: NPU device not available!")
        exit(1)

    print(f"NPU device: {torch.npu.get_device_name(0)}")
    print(f"NPU devices: {torch.npu.device_count()}")

    # Create test tensor with float32 dtype
    batch_size, hidden_size = 32, 64
    a = torch.randn(batch_size, hidden_size, device="npu", dtype=torch.float32)
    print(f"\nInput tensor shape: {a.shape}")
    print(f"Input tensor dtype: {a.dtype}")

    # Eager mode (baseline)
    print("\n--- Running Eager Mode ---")
    with torch.no_grad():
        eager_output = fn(a)
    print(f"Eager output shape: {eager_output[0].shape}")
    print(f"Eager output dtype: {eager_output[0].dtype}")
    print(f"Eager output sample: {eager_output[0][0, :5]}")

    # Compiled mode
    print("\n--- Running Compiled Mode (inductor) ---")
    torch.compiler.reset()
    compiled_fn = torch.compile(fn, backend="inductor")
    with torch.no_grad():
        compiled_output = compiled_fn(a)
    print(f"Compiled output shape: {compiled_output[0].shape}")
    print(f"Compiled output dtype: {compiled_output[0].dtype}")
    print(f"Compiled output sample: {compiled_output[0][0, :5]}")

    # Compare outputs
    print("\n--- Comparing Results ---")
    diff = (eager_output[0] - compiled_output[0]).abs().max()
    print(f"Max absolute difference: {diff}")

    # Check if outputs match
    if torch.allclose(eager_output[0], compiled_output[0], atol=1e-5, rtol=1e-5):
        print("\n" + "=" * 60)
        print("SUCCESS: Eager and compiled outputs match!")
        print("=" * 60)
        return 0
    else:
        print("\n" + "=" * 60)
        print("FAILURE: Eager and compiled outputs do NOT match!")
        print("=" * 60)
        return 1

if __name__ == "__main__":
    exit(main())

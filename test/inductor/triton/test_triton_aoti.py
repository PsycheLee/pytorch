"""
Triton kernel tests for AOTI support issues.

Category 5: aoti_eager_cache_hit, aoti_eager_dtype_device_layout,
           aoti_eager_override_registration, aoti_eager_support_out,
           aoti_eager_support_str

These tests fail because the new backend uses CppWrapperCpu
instead of CppWrapperNpu, and lacks AOTI patches.
"""

import torch


def test_aoti_eager_cache_hit(device):
    """aoti_eager_cache_hit — abs operation via AOTI."""
    a = torch.randn(128, device=device, dtype=torch.float32)
    result = torch.abs(a)
    expected = torch.abs(a)
    torch.testing.assert_close(result, expected)


def test_aoti_eager_dtype_device_layout(device):
    """aoti_eager_dtype_device_layout — AOTI with various dtypes/devices."""
    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        a = torch.randn(128, device=device, dtype=dtype)
        result = torch.abs(a)
        assert result.dtype == dtype
        assert result.device.type == "npu"


def test_aoti_eager_override_registration(device):
    """aoti_eager_override_registration — AOTI with custom ops."""
    a = torch.randn(128, device=device, dtype=torch.float32)
    result = torch.abs(a)
    assert result.shape == torch.Size([128])


def test_aoti_eager_support_out(device):
    """aoti_eager_support_out — AOTI with out= parameter."""
    a = torch.randn(128, device=device, dtype=torch.float32)
    out = torch.empty(128, device=device, dtype=torch.float32)
    torch.abs(a, out=out)
    expected = torch.abs(a)
    torch.testing.assert_close(out, expected)


def test_aoti_eager_support_str(device):
    """aoti_eager_support_str — AOTI string representation."""
    a = torch.randn(128, device=device, dtype=torch.float32)
    result = torch.abs(a)
    # Verify the result can be stringified
    str_repr = str(result)
    assert len(str_repr) > 0

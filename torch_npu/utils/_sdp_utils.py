"""
NPU adaptation for aten::_fused_sdp_choice.

Background:
    `torch._fused_sdp_choice` selects the best SDPA backend for given Q/K/V tensors.
    On NPU (PrivateUse1), this op must follow the XPU/PrivateUse1 backend semantics
    defined in TestSDPAXpuOnly.test_fused_sdp_choice_xpu:
      - Returns OVERRIDEABLE (4) when overrideable SDP is enabled and the request can
        be handled by the NPU fused attention overrideable path.
      - Returns MATH (0) when math SDP is enabled and overrideable is not selected.

Fix:
    Register a PrivateUse1 (NPU) implementation via torch.library.impl with the above
    conditional logic, consistent with the XPU PrivateUse1 backend semantics.

    CUDA-specific backends (flash_attention=1, efficient_attention=2, cudnn_attention=3)
    do not exist on NPU and should never be returned here.

References:
    pytorch/test/test_transformers.py  (TestSDPAXpuOnly.test_fused_sdp_choice_xpu, line 3907-3910)
"""

from typing import Optional

import torch

# SDPBackend enum values (stable across PyTorch versions that support SDPA)
# math=0, flash_attention=1, efficient_attention=2, cudnn_attention=3, overrideable=4, error=-1
_SDP_MATH = 0
_SDP_OVERRIDEABLE = 4

# Dtypes supported by the NPU overrideable fused attention kernel
_NPU_OVERRIDEABLE_DTYPES = {torch.float32, torch.float16, torch.bfloat16}


def _fused_sdp_choice_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> int:
    """
    NPU implementation of aten::_fused_sdp_choice.

    Returns OVERRIDEABLE (4) when overrideable SDP is enabled and the NPU fused
    attention kernel can handle the request (dropout_p == 0.0 and supported dtype),
    indicating that the NPU backend will dispatch internally via
    _scaled_dot_product_fused_attention_overrideable.

    Falls back to MATH (0) when math SDP is enabled and overrideable is not selected,
    consistent with XPU/PrivateUse1 backend semantics.

    CUDA-specific backends (flash_attention=1, efficient_attention=2) do not exist
    on NPU and are never returned here.
    """
    overrideable_enabled = torch._C._get_overrideable_sdp_enabled()
    math_enabled = torch._C._get_math_sdp_enabled()

    if overrideable_enabled and dropout_p == 0.0 and query.dtype in _NPU_OVERRIDEABLE_DTYPES:
        return _SDP_OVERRIDEABLE

    if math_enabled:
        return _SDP_MATH

    raise RuntimeError(
        "No viable backend for scaled_dot_product_attention was found. "
        "This is likely due to turning off both the math kernel and the fused kernels."
    )


def _register_fused_sdp_choice_npu():
    """Register aten::_fused_sdp_choice for the NPU (PrivateUse1) backend."""
    if hasattr(_register_fused_sdp_choice_npu, "_lib"):
        return

    lib = torch.library.Library("aten", "IMPL")
    lib.impl("_fused_sdp_choice", _fused_sdp_choice_npu, "PrivateUse1")
    # Keep a reference so the Library object is not garbage collected
    _register_fused_sdp_choice_npu._lib = lib

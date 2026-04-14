"""
NPU adaptation for aten::_fused_sdp_choice.

Background:
    `torch._fused_sdp_choice` selects the best SDPA backend for given Q/K/V tensors.
    On NPU, this op is not registered, causing a CPU fallback that returns incorrect
    backend choices (e.g., FLASH_ATTENTION for fp32, which is not valid on NPU either).

Fix:
    Register a PrivateUse1 (NPU) implementation via torch.library.impl that mirrors
    the CUDA backend selection logic adapted for NPU capabilities:
      - fp16 / bf16  -> SDPBackend.FLASH_ATTENTION (NPU Flash Attention supported)
      - fp32         -> SDPBackend.EFFICIENT_ATTENTION (Flash Attention not for fp32)
      - other dtypes -> SDPBackend.MATH (fallback to math kernel)

References:
    pytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp
    pytorch/aten/src/ATen/native/transformers/cuda/attention.cu  (_fused_sdp_choice_cuda)
"""

from typing import Optional

import torch

# SDPBackend enum values (stable across PyTorch versions that support SDPA)
# math=0, flash_attention=1, efficient_attention=2, cudnn_attention=3, error=-1
_SDP_MATH = 0
_SDP_FLASH = 1
_SDP_MEM_EFFICIENT = 2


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

    Selection logic (mirrors CUDA behavior adapted for NPU):
      1. If flash sdp is enabled and dtype is fp16/bf16 -> FLASH_ATTENTION
      2. If mem_efficient sdp is enabled               -> EFFICIENT_ATTENTION
      3. If math sdp is enabled                        -> MATH
      4. Otherwise                                     -> error (raises)
    """
    dtype = query.dtype

    # Respect global sdp enable flags (consistent with CUDA path)
    flash_enabled = torch._C._get_flash_sdp_enabled()
    mem_eff_enabled = torch._C._get_mem_efficient_sdp_enabled()
    math_enabled = torch._C._get_math_sdp_enabled()

    # NPU Flash Attention supports fp16 and bf16 only.
    _flash_supported_dtypes = {torch.float16, torch.bfloat16}

    if flash_enabled and dtype in _flash_supported_dtypes:
        return _SDP_FLASH

    # NPU mem-efficient attention is the expected fused path for fp32 inputs.
    if mem_eff_enabled and dtype == torch.float32:
        return _SDP_MEM_EFFICIENT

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

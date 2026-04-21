import torch

_SDP_OVERRIDEABLE = 4


def _fused_sdp_choice_npu(query, key, value, attn_mask=None, dropout_p=0.0,
                           is_causal=False, scale=None, enable_gqa=False) -> int:
    return _SDP_OVERRIDEABLE


def _register_fused_sdp_choice_npu():
    aten_lib = torch.library.Library("aten", "IMPL")
    aten_lib.impl("_fused_sdp_choice", _fused_sdp_choice_npu, "PrivateUse1")

import torch

_SDP_OVERRIDEABLE = 4

lib = torch.library.Library("aten", "IMPL")


def _fused_sdp_choice_npu(query, key, value, attn_mask=None,
                           dropout_p=0.0, is_causal=False,
                           scale=None, enable_gqa=False):
    """NPU version of SDP backend selection logic.
    Always returns OVERRIDEABLE(4) to let NPU backend handle all cases.
    """
    return _SDP_OVERRIDEABLE


lib.impl("_fused_sdp_choice", _fused_sdp_choice_npu, "PrivateUse1")

# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FA v3 (npu_fusion_attention_v3) Graph Handlers.

This module defines the NPU Graph operator handlers for the
``npu_fusion_attention_v3`` (forward) and
``npu_fusion_attention_grad_v3`` (backward) operator families.

Structure: ``_FA3TensorListOutHandler`` provides ``postprocess_result`` (return
``kwargs["out"]``).  ``FA3ForwardHandler`` and ``FA3BackwardHandler`` inherit
it and each implement ``update_args`` and ``prepare_capture``; both
``.default`` and ``.out`` are registered on the same handler class.

For TND + Dropout scenarios:
- Memory would increase 2-4x if captured in ACLgraph
- Solution: automatic fallback to eager mode via graph partition
- ``should_fallback_to_eager`` and ``check_aclgraph_support_for_fa`` helpers
"""
__all__ = []

import torch
import torch_npu
from typing import Optional, Tuple, Any

from .npugraph_handler import NpuGraphOpHandler, register_npu_graph_handler


# ========================= Fallback Helpers ================================

def should_fallback_to_eager(input_layout: str, keep_prob: float) -> bool:
    """Determine if FA should fallback to eager mode instead of ACLgraph.

    Rules:
    - BNSD: always support ACLgraph (returns False)
    - TND + keep_prob < 1: fallback (Dropout with dynamic seq length)
    - TND + keep_prob == 0: fallback (boundary case, not meaningful)
    - TND + keep_prob == 1.0: can support ACLgraph (no Dropout)

    Args:
        input_layout: "BNSD" or "TND"
        keep_prob: Dropout keep probability

    Returns:
        True if should fallback to eager, False otherwise
    """
    if input_layout == "BNSD":
        return False  # BNSD always supports ACLgraph

    # TND layout
    if keep_prob >= 0 and keep_prob < 1:
        # Dropout enabled or boundary case
        return True  # Fallback to eager

    return False  # TND without Dropout can use ACLgraph


def check_aclgraph_support_for_fa(input_layout: str, keep_prob: float) -> None:
    """Check if FA can be captured in ACLgraph.

    If not supported, raise informative error.
    This is called when user directly uses ACLgraph atomic interface.

    Args:
        input_layout: "BNSD" or "TND"
        keep_prob: Dropout keep probability

    Raises:
        NotImplementedError: If TND + Dropout is used in ACLgraph
    """
    if should_fallback_to_eager(input_layout, keep_prob):
        raise NotImplementedError(
            f"TND layout with Dropout (keep_prob={keep_prob}) is not supported in ACLgraph. "
            f"Reason: Dynamic actual_seq_length causes memory allocation issues in ACLgraph "
            f"(memory would need to be allocated for max sequence length, causing 2-4x memory increase).\n"
            f"Solution: Use torch.compile with graph partition, which will automatically "
            f"fallback FA to eager mode while other ops still sink to ACLgraph.\n"
            f"Example:\n"
            f"  model = torch.compile(model, backend='npugraphs')\n"
            f"  # FA will be automatically partitioned and executed in eager mode"
        )


# ========================= FA v3 Handlers ================================

class _FA3TensorListOutHandler(NpuGraphOpHandler):
    """Base for FA v3 handlers whose ``out`` kwarg is a ``TensorList``.

    Returns ``kwargs["out"]`` from ``postprocess_result`` so callers get a
    Python list instead of the raw C++ return.
    """

    @classmethod
    def postprocess_result(cls, result, kwargs):
        return kwargs["out"]


# ========================= FA v3 Forward Handler ================================

@register_npu_graph_handler([
    "npu_fusion_attention_v3",
    "npu_fusion_attention_v3.default",
    "npu_fusion_attention_v3.out",
])
class FA3ForwardHandler(_FA3TensorListOutHandler):
    """FA v3 forward: ``.default`` pre-allocates and swaps to ``.out``; ``.out`` passthrough."""

    @classmethod
    def update_args(cls, record, update_input):
        """Update actual_seq_qlen and actual_seq_kvlen during graph replay."""
        # actual_seq_qlen is at index 14 in the v3 signature
        # actual_seq_kvlen is at index 15
        # Signature: query(0), key(1), value(2), head_num(3), input_layout(4),
        #            pse(5), padding_mask(6), atten_mask(7), scale(8), keep_prob(9),
        #            pre_tockens(10), next_tockens(11), inner_precise(12), prefix(13),
        #            actual_seq_qlen(14), actual_seq_kvlen(15), ...
        if "actual_seq_qlen" in update_input and len(record.args) > 14:
            record.args[14] = update_input["actual_seq_qlen"]

        if "actual_seq_kvlen" in update_input and len(record.args) > 15:
            record.args[15] = update_input["actual_seq_kvlen"]

    @classmethod
    def prepare_capture(cls, func, args, kwargs):
        """Prepare FA v3 for graph capture.

        For BNSD scenarios:
        1. Pre-allocate output tensors
        2. Convert .default call to .out call with pre-allocated outputs

        For TND + Dropout scenarios:
        - Raise NotImplementedError, guide user to use graph partition
        """
        # Extract parameters for fallback check
        # Forward signature: query(0), key(1), value(2), head_num(3), input_layout(4),
        #                    pse(5), padding_mask(6), atten_mask(7), scale(8), keep_prob(9), ...
        input_layout = kwargs.get('input_layout', args[4] if len(args) > 4 else 'BNSD')
        keep_prob = kwargs.get('keep_prob', args[9] if len(args) > 9 else 1.0)

        # Check if should fallback to eager
        if should_fallback_to_eager(input_layout, keep_prob):
            check_aclgraph_support_for_fa(input_layout, keep_prob)

        # BNSD scenario: convert to .out call
        # The .out interface is exposed to torch_npu namespace (same as IFA)
        func_out = torch_npu.npu_fusion_attention_v3.out
        if func is func_out:
            # Already calling .out, passthrough
            return func, args, kwargs

        # Pre-allocate output tensors based on input shapes
        # Get query tensor from args
        query = args[0] if len(args) > 0 else kwargs.get('query')

        # Shape inference for output tensors
        # NOTE: Requires operator-provided infershape API when available.
        # Current: Use empty_like for simplified shape inference.
        # This works correctly but may not be optimal for all layouts.
        # TODO: Replace with torch_npu.npu_fusion_attention_v3_infershape(...) when算子提供
        attention_score = torch.empty_like(query)
        softmax_max = torch.empty_like(query, dtype=torch.float32)
        softmax_sum = torch.empty_like(query, dtype=torch.float32)
        softmax_out = torch.empty_like(query)
        seed = torch.empty(1, dtype=torch.int64, device=query.device)
        offset = torch.empty(1, dtype=torch.int64, device=query.device)

        # Workspace calculation for ACLgraph update
        # NOTE: Requires operator-provided get_max_workspace API when available.
        # Current: Not set (C++ will use default workspace handling).
        # TODO: Replace with torch_npu.npu_fusion_attention_v3_get_max_workspace(...) when算子提供

        # Set up out kwargs
        kwargs['out'] = [attention_score, softmax_max, softmax_sum, softmax_out, seed, offset]

        return func_out, args, kwargs


# ========================= FA v3 Backward Handler ================================

@register_npu_graph_handler([
    "npu_fusion_attention_grad_v3",
    "npu_fusion_attention_grad_v3.default",
    "npu_fusion_attention_grad_v3.out",
])
class FA3BackwardHandler(_FA3TensorListOutHandler):
    """FA v3 backward: ``.default`` pre-allocates and swaps to ``.out``; ``.out`` passthrough."""

    @classmethod
    def update_args(cls, record, update_input):
        """Update actual_seq_qlen and actual_seq_kvlen during graph replay."""
        # actual_seq_qlen is at index 21 in the backward v3 signature
        # actual_seq_kvlen is at index 22
        # Signature: query(0), key(1), value(2), dy(3), head_num(4), input_layout(5),
        #            pse(6), padding_mask(7), atten_mask(8), softmax_max(9),
        #            softmax_sum(10), softmax_in(11), attention_in(12), scale_value(13),
        #            keep_prob(14), pre_tockens(15), next_tockens(16), inner_precise(17),
        #            seed(18), offset(19), prefix(20), actual_seq_qlen(21), actual_seq_kvlen(22), ...
        if "actual_seq_qlen" in update_input and len(record.args) > 21:
            record.args[21] = update_input["actual_seq_qlen"]

        if "actual_seq_kvlen" in update_input and len(record.args) > 22:
            record.args[22] = update_input["actual_seq_kvlen"]

    @classmethod
    def prepare_capture(cls, func, args, kwargs):
        """Prepare FA v3 backward for graph capture."""
        # Backward signature: query(0), key(1), value(2), dy(3), head_num(4), input_layout(5), ...
        input_layout = kwargs.get('input_layout', args[5] if len(args) > 5 else 'BNSD')
        keep_prob = kwargs.get('keep_prob', args[14] if len(args) > 14 else 1.0)

        if should_fallback_to_eager(input_layout, keep_prob):
            check_aclgraph_support_for_fa(input_layout, keep_prob)

        # Convert to .out call if not already
        # The .out interface is exposed to torch_npu namespace (same as IFA)
        func_out = torch_npu.npu_fusion_attention_grad_v3.out
        if func is func_out:
            return func, args, kwargs

        # Pre-allocate output gradient tensors
        query = args[0] if len(args) > 0 else kwargs.get('query')
        key = args[1] if len(args) > 1 else kwargs.get('key')
        value = args[2] if len(args) > 2 else kwargs.get('value')
        pse = kwargs.get('pse', args[6] if len(args) > 6 else None)
        # Backward signature: ... actual_seq_kvlen(22), sparse_mode(23), gen_mask_parallel(24),
        #                     sync(25), softmax_layout(26), sink(27)
        sink = kwargs.get('sink', args[27] if len(args) > 27 else None)

        dq = torch.empty_like(query)
        dk = torch.empty_like(key)
        dv = torch.empty_like(value)
        # Use explicit dtype/device for consistency with register_fake implementation
        dpse = torch.empty_like(pse) if pse is not None else torch.empty(0, dtype=query.dtype, device=query.device)
        dsink = torch.empty_like(sink) if sink is not None else torch.empty(0, dtype=query.dtype, device=query.device)

        kwargs['out'] = [dq, dk, dv, dpse, dsink]

        return func_out, args, kwargs

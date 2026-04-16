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
"""
__all__ = []

import torch
import torch_npu
from typing import Optional, Tuple, Any

from .npugraph_handler import NpuGraphOpHandler, register_npu_graph_handler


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
        1. Pre-allocate output tensors by calling infer_output interface
        2. Pre-allocate workspace for ACLgraph update optimization
        3. Convert .default call to .out call with pre-allocated outputs and workspace

        The .out interface enables zero-allocation replay during graph update phase.
        Workspace allows C++ layer to use EXEC_UPDATE_* path for incremental computation.
        """
        # Check if already calling .out interface - passthrough in that case
        func_out = torch_npu.npu_fusion_attention_v3.out
        if func is func_out:
            return func, args, kwargs

<<<<<<< HEAD
=======
        # BNSD does not need update; keep original op path.
        input_layout = kwargs.get('input_layout') or (args[4] if len(args) > 4 else None)
        if input_layout == 'BNSD':
            return func, args, kwargs

>>>>>>> 48a953527 ([feat][v2.9.0] Add FA v3 ACLgraph adaptation support)
        # Extract query tensor for validation
        query = args[0] if len(args) > 0 else kwargs.get('query')
        if query is None:
            raise ValueError("Cannot infer output shapes: query tensor not found in args or kwargs")

        # ==================== Step 1: Pre-allocate output tensors via infer_output ====================
<<<<<<< HEAD
        # Call the operator-provided infer_output API to get correctly shaped output tensors
        # This ensures accurate memory allocation based on input layout and parameters
=======
>>>>>>> 48a953527 ([feat][v2.9.0] Add FA v3 ACLgraph adaptation support)
        attention_score, softmax_max, softmax_sum, softmax_out, seed, offset = \
            torch_npu._npu_fusion_attention_v3_infer_output(*args, **kwargs)

        # ==================== Step 2: Pre-allocate workspace ====================
<<<<<<< HEAD
        # Workspace is used by ACLNN for internal state management during update phase.
        # When workspace is provided to .out interface:
        #   - C++ layer uses EXEC_UPDATE_NPU_NO_FORMAT_CHECK_CMD (optimized path)
        #   - Enables incremental computation and state reuse across updates
        # When workspace is NOT provided:
        #   - C++ layer falls back to EXEC_NPU_NO_FORMAT_CHECK_CMD (standard path)
=======
>>>>>>> 48a953527 ([feat][v2.9.0] Add FA v3 ACLgraph adaptation support)
        workspace = torch_npu._npu_fusion_attention_v3_get_max_workspace(*args, **kwargs)

        # ==================== Step 3: Setup .out call ====================
        kwargs['workspace'] = workspace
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
        """Prepare FA v3 backward for graph capture.

        Pre-allocate output gradient tensors by calling infer_output interface.
        Converts .default call to .out call for zero-allocation replay.

        The backward pass also benefits from workspace optimization during update,
        though the performance impact is typically less significant than forward.
        """
        # Check if already calling .out interface - passthrough in that case
        func_out = torch_npu.npu_fusion_attention_grad_v3.out
        if func is func_out:
            return func, args, kwargs

<<<<<<< HEAD
=======
        # BNSD does not need update operation (per task.md)
        input_layout = kwargs.get('input_layout') or (args[5] if len(args) > 5 else None)
        if input_layout == 'BNSD':
            return func, args, kwargs

>>>>>>> 48a953527 ([feat][v2.9.0] Add FA v3 ACLgraph adaptation support)
        # Extract input tensors for validation
        query = args[0] if len(args) > 0 else kwargs.get('query')
        key = args[1] if len(args) > 1 else kwargs.get('key')
        value = args[2] if len(args) > 2 else kwargs.get('value')

        if query is None or key is None or value is None:
            raise ValueError("Cannot infer output shapes: query/key/value tensor not found")

        # ==================== Step 1: Pre-allocate gradient output tensors via infer_output ====================
<<<<<<< HEAD
        # Call the operator-provided infer_output API to get correctly shaped gradient tensors
        # This ensures accurate memory allocation for backward pass
=======
>>>>>>> 48a953527 ([feat][v2.9.0] Add FA v3 ACLgraph adaptation support)
        dq, dk, dv, dpse, dsink = \
            torch_npu._npu_fusion_attention_grad_v3_infer_output(*args, **kwargs)

        # ==================== Step 2: Pre-allocate workspace ====================
<<<<<<< HEAD
        # Workspace optimization for backward pass (similar to forward)
=======
>>>>>>> 48a953527 ([feat][v2.9.0] Add FA v3 ACLgraph adaptation support)
        workspace = torch_npu._npu_fusion_attention_grad_v3_get_max_workspace(*args, **kwargs)

        # ==================== Step 3: Setup .out call ====================
        kwargs['workspace'] = workspace
        kwargs['out'] = [dq, dk, dv, dpse, dsink]

        return func_out, args, kwargs

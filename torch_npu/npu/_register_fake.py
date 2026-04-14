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

"""
Fake tensor implementations for NPUGraphs FA v3 APIs.

These use register_fake instead of register_meta to support:
- CPU Tensor outputs with non-zero dimensions (actual_seq_qlen, actual_seq_kvlen)
- seed/offset as Tensor returns
- PT2.9+ compatibility with fake_tensor_prefer_device_type

For PT2.9+, ensure torch._functorch.config.fake_tensor_prefer_device_type is set.
"""

import torch
from torch.library import register_fake


@register_fake("npu::npu_fusion_attention_v3")
def npu_fusion_attention_forward_v3_fake(
    query, key, value, head_num, input_layout, 
    pse=None, padding_mask=None, atten_mask=None, 
    scale=1.0, keep_prob=1.0, 
    pre_tockens=2147483647, next_tockens=2147483647,
    inner_precise=0, prefix=None, 
    actual_seq_qlen=None, actual_seq_kvlen=None, 
    sparse_mode=0, gen_mask_parallel=True, sync=False, 
    softmax_layout="", sink=None
):
    """
    Fake tensor implementation for npu_fusion_attention_v3 forward.
    
    Args:
        query: Query tensor, shape depends on input_layout
        key: Key tensor
        value: Value tensor
        head_num: Number of attention heads
        input_layout: "BNSD" or "TND"
        pse: Optional positional encoding
        padding_mask: Optional padding mask
        atten_mask: Optional attention mask
        scale: Scaling factor for QK^T
        keep_prob: Dropout keep probability
        pre_tockens: Prefix tokens for causal mask
        next_tockens: Next tokens for causal mask
        inner_precise: Internal precision mode
        prefix: Optional prefix for prefix encoding (SymInt[])
        actual_seq_qlen: Actual sequence lengths for Q (CPU Tensor)
        actual_seq_kvlen: Actual sequence lengths for KV (CPU Tensor)
        sparse_mode: Sparse attention mode
        gen_mask_parallel: Whether to generate mask in parallel
        sync: Whether to synchronize
        softmax_layout: Softmax layout
        sink: Optional sink tensor
    
    Returns:
        Tuple of (attention_score, softmax_max, softmax_sum, softmax_out, seed, offset)
        - attention_score: Attention output, shape depends on input_layout
        - softmax_max: Max values for softmax numerics
        - softmax_sum: Sum values for softmax numerics
        - softmax_out: Softmax output
        - seed: Random seed as Tensor (1x1), NPU in ACLgraph, CPU otherwise
        - offset: Random offset as Tensor (1x1), NPU in ACLgraph, CPU otherwise
    """
    # Get query shape information
    query_shape = query.shape
    query_dtype = query.dtype
    query_device = query.device
    
    # Calculate output shape based on input_layout
    # BNSD: [batch, num_heads, seq_len, dim]
    # TND: [total_seq, num_heads, dim]
    if input_layout == "BNSD":
        # query shape: [batch, seq_len, num_heads, dim] or [batch, num_heads, seq_len, dim]
        # Assuming BNSD format for output
        batch_size = query_shape[0]
        if len(query_shape) == 4:
            seq_len = query_shape[2] if query_shape[1] == head_num else query_shape[1]
            out_shape = (batch_size, head_num, seq_len, query_shape[3])
        else:
            # 3D tensor
            seq_len = query_shape[1]
            out_shape = (batch_size, head_num, seq_len, query_shape[2])
    else:  # TND
        # query shape: [total_seq, num_heads, dim]
        total_seq = query_shape[0]
        out_shape = (total_seq, head_num, query_shape[2])
    
    # Create fake output tensors with appropriate shapes and dtypes
    attention_score = torch.empty(out_shape, dtype=query_dtype, device=query_device)
    softmax_max = torch.empty(out_shape, dtype=torch.float32, device=query_device)
    softmax_sum = torch.empty(out_shape, dtype=torch.float32, device=query_device)
    softmax_out = torch.empty(out_shape, dtype=query_dtype, device=query_device)
    
    # seed/offset as Tensor (1x1)
    # In ACLgraph: NPU Tensor, otherwise: CPU Tensor
    # For fake tensor, we use the same device as query
    seed = torch.empty((1,), dtype=torch.int64, device=query_device)
    offset = torch.empty((1,), dtype=torch.int64, device=query_device)
    
    return attention_score, softmax_max, softmax_sum, softmax_out, seed, offset


@register_fake("npu::npu_fusion_attention_grad_v3")
def npu_fusion_attention_backward_v3_fake(
    query, key, value, dy, head_num, input_layout,
    pse=None, padding_mask=None, atten_mask=None,
    softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None,
    scale_value=1.0, keep_prob=1.0,
    pre_tockens=2147483647, next_tockens=2147483647,
    inner_precise=0, seed=None, offset=None,
    prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None,
    sparse_mode=0, gen_mask_parallel=True, sync=False,
    softmax_layout="", sink=None
):
    """
    Fake tensor implementation for npu_fusion_attention_grad_v3 backward.
    
    Args:
        query: Query tensor (from forward)
        key: Key tensor (from forward)
        value: Value tensor (from forward)
        dy: Gradient of output
        head_num: Number of attention heads
        input_layout: "BNSD" or "TND"
        pse: Optional positional encoding (from forward)
        padding_mask: Optional padding mask (from forward)
        atten_mask: Optional attention mask (from forward)
        softmax_max: Softmax max (from forward)
        softmax_sum: Softmax sum (from forward)
        softmax_in: Softmax input (from forward)
        attention_in: Attention input (from forward)
        scale_value: Scaling factor for gradient
        keep_prob: Dropout keep probability
        pre_tockens: Prefix tokens for causal mask
        next_tockens: Next tokens for causal mask
        inner_precise: Internal precision mode
        seed: Random seed Tensor (from forward, optional)
        offset: Random offset Tensor (from forward, optional)
        prefix: Optional prefix for prefix encoding (SymInt[])
        actual_seq_qlen: Actual sequence lengths for Q (CPU Tensor)
        actual_seq_kvlen: Actual sequence lengths for KV (CPU Tensor)
        sparse_mode: Sparse attention mode
        gen_mask_parallel: Whether to generate mask in parallel
        sync: Whether to synchronize
        softmax_layout: Softmax layout
        sink: Optional sink tensor
    
    Returns:
        Tuple of (dq, dk, dv, dpse, dsink)
        - dq: Gradient of query
        - dk: Gradient of key
        - dv: Gradient of value
        - dpse: Gradient of pse (empty if pse is None)
        - dsink: Gradient of sink (empty if sink is None)
    """
    # Return fake tensors with same shape as inputs
    dq = torch.empty_like(query)
    dk = torch.empty_like(key)
    dv = torch.empty_like(value)
    
    # pse gradient (optional)
    if pse is not None:
        dpse = torch.empty_like(pse)
    else:
        dpse = torch.empty(0, dtype=query.dtype, device=query.device)
    
    # sink gradient (optional)
    if sink is not None:
        dsink = torch.empty_like(sink)
    else:
        dsink = torch.empty(0, dtype=query.dtype, device=query.device)
    
    return dq, dk, dv, dpse, dsink

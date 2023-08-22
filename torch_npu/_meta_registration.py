import math
from enum import Enum
from typing import List, Optional, Sequence, Tuple, Union, String

import torch
import torch._prims_common as utils
from torch import SymBool, SymFloat, Tensor, SymInt
from torch._decomp import (
    _add_op_to_registry,
    _convert_out_params,
    global_decomposition_table,
    meta_table,
)
from torch._ops import OpOverload
from torch._prims import _elementwise_meta, ELEMENTWISE_PRIM_TYPE_PROMOTION_KIND
from torch._prims_common import (
    corresponding_complex_dtype,
    corresponding_real_dtype,
    elementwise_dtypes,
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    IntLike,
    make_contiguous_strides_for,
    TensorLike,
)

from torch._prims_common.wrappers import (
    _maybe_resize_out,
    _resize_output_check,
    _safe_copy_out,
    out_wrapper,
)
from torch._refs import _broadcast_shapes, _maybe_broadcast
from torch.fx.experimental.symbolic_shapes import (
    _constrain_range_for_size,
    constrain_range,
)
from torch.utils._pytree import tree_map


aten = torch.ops.aten

_meta_lib_dont_use_me_use_register_meta = torch.library.Library("aten", "IMPL", "Meta")


def register_meta(op):
    def wrapper(fn):
        fn = _convert_out_params(fn)

        def register(op):
            _add_op_to_registry(meta_table, op, fn)

        tree_map(register, op)
        return fn

    return wrapper


def toRealValueType(dtype):
    from_complex = {
        torch.complex32: torch.half,
        torch.cfloat: torch.float,
        torch.cdouble: torch.double,
    }
    return from_complex.get(dtype, dtype)


def check_inplace_broadcast(self_shape, *args_shape):
    broadcasted_shape = tuple(_broadcast_shapes(self_shape, *args_shape))
    torch._check(
        broadcasted_shape == self_shape,
        lambda: f"output with shape {self_shape} doesn't match the broadcast shape {broadcasted_shape}",
    )


@register_meta(aten.npu_prompt_flash_attention)
def meta_npu_prompt_flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    num_heads: int,
    input_layout: str,
    padding_mask: Tensor = None,
    atten_mask: Tensor = None,
    actual_seq_lengths: List[SymInt] = None,
    scale_value: float = 1.0,
    pre_tokens: int = 2147483647,
):
    return torch.empty(query.shape, dtype=query.dtype, device=query.device)


@register_meta(aten.npu_incre_flash_attention)
def meta_npu_incre_flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    num_heads: int,
    input_layout: str,
    padding_mask: Tensor = None,
    atten_mask: Tensor = None,
    actual_seq_lengths: List[SymInt] = None,
    scale_value: float = 1.0,
):
    return torch.empty(query.shape, dtype=query.dtype, device=query.device)
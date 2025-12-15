import os

import torch

from .config import inductor_indirect_memory_simt_template

aten = torch.ops.aten
tr_c10d = torch.ops.tr_c10d
prims = torch.ops.prims
npu = torch.ops.npu

GENERATE_LIST = [
    aten.copy_,
    prims.device_put,
    prims.iota,
    aten.full,
    aten.mul,
    aten.add,
    aten.sub,
    aten.div,
    aten.exp,
    aten.maximum,
    aten.sum,
    aten.select,
    aten.unsqueeze,
    aten.repeat,
    aten.clone,
    aten.reshape,
    aten.where,
    aten.lt,
    aten.minimum,
    aten.gt,
    aten.le,
    aten.ceil,
    aten.floor,
    aten.rsqrt,
    aten.abs,
    aten.log,
    aten.bitwise_xor,
    aten.amax,
    # backward
    prims.convert_element_type,
    aten.min,
    aten.max,
    aten.erf,
    aten.argmax,
    aten.argmin,
    aten.clamp_min,
    aten.slice,
    aten.neg,
    aten.cat,
    aten.arange,
    aten.expand,
    aten.eq,
    aten.where,
    aten.scalar_tensor,
    aten.ge,
    aten.permute,
    aten.sqrt,
    aten.relu,
    aten.clamp,
    aten.clamp_max,
    aten.mean,
    npu.npu_dtype_cast,
    npu._npu_dtype_cast,
    aten.select_scatter,
    aten.slice_scatter,
    prims.broadcast_in_dim,
    prims.maximum,
    aten.ne,
    aten.sigmoid,
    aten.sign,
    aten.logical_and,
    aten.logical_or,
    aten.logical_not,
    aten.pow,
    aten.gelu,
    aten.tanh,
    aten.isnan,
    aten.bitwise_and,
    aten.squeeze,
    aten.copy,
    aten.reciprocal,
    aten.mm,
    aten.bmm,
    aten.copy_,
    aten.addmm,
    aten.native_layer_norm,
    aten.sin,
    aten.cos,
]


GENERATE_LIST2 = [
    "foreach"
]

FALLBACK_LIST = []

# Delete these op in lowering list and then update lowering list with new lowering,
# otherwise, it will not use npu overload lowering.
LOWERING_OVERLOAD_OP = [
    aten.cumsum,
    aten.mean,
    aten.max,
    aten.min,
    aten.amin,
    aten.amax,
    aten.argmax,
    aten.argmin,

    aten.var_mean,
    aten.var,

    aten.split,
    aten.split_with_sizes,
    aten.nll_loss_forward,
    aten.cat,
    aten.mm,
    aten.bmm,
    aten.addmm,
]


if os.getenv("TRITON_GATHER_FUSION"):
    GENERATE_LIST.append(aten.gather)
    LOWERING_OVERLOAD_OP.append(aten.gather)


if os.getenv("TRITON_STORE_FUSION"):
    GENERATE_LIST.append(aten.index_put_)
    GENERATE_LIST.append(aten.index_put)
    GENERATE_LIST.append(aten._unsafe_index_put)
    LOWERING_OVERLOAD_OP.append(aten.index_put_)
    LOWERING_OVERLOAD_OP.append(aten.index_put)
    LOWERING_OVERLOAD_OP.append(aten._unsafe_index_put)


if os.getenv("TRITON_SCATTER_FUSION"):
    GENERATE_LIST.append(aten.scatter)
    GENERATE_LIST.append(aten.scatter_)
    GENERATE_LIST.append(aten.scatter_reduce)
    GENERATE_LIST.append(aten.scatter_reduce_)
    LOWERING_OVERLOAD_OP.append(aten.scatter)
    LOWERING_OVERLOAD_OP.append(aten.scatter_)
    LOWERING_OVERLOAD_OP.append(aten.scatter_reduce)
    LOWERING_OVERLOAD_OP.append(aten.scatter_reduce_)


if os.getenv("TRITON_INDEX_FUSION"):
    GENERATE_LIST.append(aten.index)
    GENERATE_LIST.append(aten._unsafe_index)


if os.getenv("TRITON_EMBEDDING_FUSION"):
    GENERATE_LIST.append(aten.embedding)


if inductor_indirect_memory_simt_template and os.getenv("TRITON_EMBEDDING_FUSION"):  
    LOWERING_OVERLOAD_OP.append(aten.embedding)

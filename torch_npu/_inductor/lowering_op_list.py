import torch
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_mutation
from .config import inductor_indirect_memory_mode

aten = torch.ops.aten
tr_c10d = torch.ops.tr_c10d
prims = torch.ops.prims
npu = torch.ops.npu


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

    aten.cat,
    aten.mm,
    aten.bmm,
    aten.addmm,
    torch.ops.higher_order.flex_attention,
    torch.ops.higher_order.flex_attention_backward,
]

INDIRECT_MEM_OVERLOAD_LIST = [
    aten.embedding,
    aten.gather,
    aten.index,
    aten._unsafe_index,
    aten.index_put_,
    aten.index_put,
    aten._unsafe_index_put,
    aten.scatter,
    aten.scatter_,
    aten.scatter_reduce,
    aten.scatter_reduce_,
]

if inductor_indirect_memory_mode:
    if inductor_indirect_memory_mode == "simt_template":
        LOWERING_OVERLOAD_OP += INDIRECT_MEM_OVERLOAD_LIST

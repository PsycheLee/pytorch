
import torch
from torch.distributed.tensor._op_schema import OpSchema, RuntimeSchemaInfo
from torch.distributed.tensor._ops.registration import register_op_strategy
from torch.distributed.tensor._ops._pointwise_ops import pointwise_strategy


npu = torch.ops.npu


pointwise_ops = [
    npu.npu_dtype_cast.default,
    npu._npu_dtype_cast.default,
    npu.npu_dtype_cast_backward.default,
    npu._npu_dtype_cast_backward.default
]


def linear_pointwise_strategy(op_schema: OpSchema):
    return pointwise_strategy(op_schema, 0)


for op in pointwise_ops:
    register_op_strategy(
        op, schema_info=RuntimeSchemaInfo(static_kwargkey=["out"])
    )(linear_pointwise_strategy)

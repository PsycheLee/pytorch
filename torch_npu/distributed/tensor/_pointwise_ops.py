
import torch
from torch.distributed.tensor._op_schema import OpSchema, RuntimeSchemaInfo
from torch.distributed.tensor._ops.registration import register_op_strategy
from torch.distributed.tensor._ops._pointwise_ops import pointwise_strategy


npu = torch.ops.npu


pointwise_ops = {
    npu.npu_dtype_cast.default: 0,
    npu._npu_dtype_cast.default: 0,
    npu.npu_dtype_cast_backward.default: 0,
    npu._npu_dtype_cast_backward.default: 0,
}


def linear_pointwise_strategy(op_schema: OpSchema):
    linearity_type = pointwise_ops.get(op_schema.op, -1)
    return pointwise_strategy(op_schema, linearity=linearity_type)


for op in pointwise_ops:
    register_op_strategy(
        op, schema_info=RuntimeSchemaInfo(static_kwargkey=["out"])
    )(linear_pointwise_strategy)

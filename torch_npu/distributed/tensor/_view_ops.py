import torch
from torch.distributed.tensor._ops._view_ops import register_op_strategy_map
<<<<<<< HEAD
=======


>>>>>>> origin/v2.7.1
npu = torch.ops.npu


register_op_strategy_map(npu.npu_transpose.default, torch.permute)

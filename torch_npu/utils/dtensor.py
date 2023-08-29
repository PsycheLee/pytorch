import torch

from torch.distributed._tensor.ops.common_rules import pointwise_rule
from torch.distributed._tensor.ops.utils import register_prop_rule

aten = torch.ops.aten
pointwise_ops = [
    aten.isclose.default,
    aten.isfinite.default,
    aten.true_divide.Scalar,
    aten.true_divide.Tensor,
    aten.true_divide.out,
    aten.true_divide_.Scalar,
    aten.true_divide_.Tensor,
]

def register_ops_under_dtensor_rules():
    # pointwise rules
    for op in pointwise_ops:
        register_prop_rule(op)(pointwise_rule)

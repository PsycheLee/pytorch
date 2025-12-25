import operator
import torch
from torch import fx, nn


aten = torch.ops.aten


def _is_valid_node(node: fx.Node) -> bool:
    return isinstance(node, fx.Node) and node.op == "call_function"


def check_op(node: fx.Node, target) -> bool:
    return _is_valid_node(node) and node.target == target


def check_slice_op(node: fx.Node) -> bool:
    return check_op(node, aten.slice.Tensor)


def get_shape(node: fx.Node):
    return node.meta['val'].shape
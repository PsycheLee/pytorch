from typing import Any, Tuple, Union
import torch
from torch import fx, nn
from torch.fx.operator_schemas import normalize_function, normalize_module


aten = torch.ops.aten


def check_cat_op(node: fx.Node):
    is_cat = _is_valid_node(node, aten,cat.default)
    if is_cat:
        if len(node.args) == 1:
            return True, 0
        else:
            return True, node.args[1]
    else:
        return False, 0


def check_op(node: fx.Node, target) -> bool:
    return _is_valid_node(node) and node.target == target


def _is_valid_node(node: fx.Node) -> bool:
    return isinstance(node, fx.Node) and node.op == "call_function"


def is_zero_like(node: Any) -> bool:
    if type(node) in (int, float):
        return node == 0
    elif isinstance(node, fx.Node):
        return node.target in (
            aten.zeros.default, 
            aten.zeros_like.default
        )
    return False


def is_one_like(node: Any) -> bool:
    if type(node) in (int, float):
        return node == 1
    elif isinstance(node, fx.Node):
        return node.target in (
            aten.ones.default, 
            aten.ones_like.default
        )
    return False


def get_input_node(node, idx):
    if node.op == "call_function":
        args_kwargs = normalize_function(node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=False)
    elif node.op == "call_module":
        root = node.graph.owning_module
        args_kwargs = normalize_module(
            root,
            node.target,
            node.args,
            node.kwargs,
            normalize_to_only_use_kwargs=False
        )
    else:
        args_kwargs = None
    if args_kwargs is not None:
        args, _ = args_kwargs
        if idx < len(args) and idx >= -len(args):
            return args[idx]
    return None


def get_input_kw_node(node, key):
    if node.op == "call_function":
        args_kwargs = normalize_function(node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True)
    elif node.op == "call_module":
        root = node.graph.owning_module
        args_kwargs = normalize_module(node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True)
    else:
        args_kwargs = None
    if args_kwargs is not None:
        _, kwargs = args_kwargs
        if key in kwargs:
            return kwargs[key]
    return None


def check_squeeze_op(node: fx.Node) -> bool:
    return (
        check_op(node, torch.ops.aten.squeeze.default)
        or check_op(node, torch.ops.aten.squeeze.dim)
        or check_op(node, torch.ops.aten.squeeze.dims)
    )


def check_unsqueeze_op(node: fx.Node) -> bool:
    return check_op(node, aten.unsqueeze.default)


def check_where_op(node: fx.Node) -> bool:
    return check_op(node, aten.where.self)


def check_mul_op(node: fx.Node) -> bool:
    return check_op(node, aten.mul.Tensor)


def check_view(node):
    if (not check_op(node, aten._unsafe_view.default)) and (not check_op(node, aten.view.default)) and (not check_op(node, aten.reshape.default)):
        return False
    return True


def check_act_op(
    node: fx.Node,
) -> Tuple[bool, Union[fx.Node, None], Union[Tuple[Union[fx.Node, None], bool], None]]:
    if not _is_valid_node(node):
        return False, None
    if node.target == aten.silu.default:
        return True, "silu"
    if node.target == aten.gelu.default:
        return True, "gelu"
    if node.target == aten.relu.default:
        return True, "relu"
    if node.target == aten.sigmoid.default:
        return True, "sigmoid"
    return False, None


def check_add_op(node: fx.Node) -> bool:
    return check_op(node, aten.add.Tensor)


def check_sub_op(node: fx.Node) -> bool:
    return check_op(node, aten.sub.Tensor)


def check_div_op(node: fx.Node) -> bool:
    return check_op(node, aten.div.Tensor)
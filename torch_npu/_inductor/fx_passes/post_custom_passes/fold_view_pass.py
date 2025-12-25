import torch
import torch.fx as fx
from .register_custom_pass import register_post_pass
from ...config import log
from ..utils.get_binary_fold_result import get_node_shape


@register_post_pass()
def view_fold_pass0(graph) -> None:
    changed = False
    view_tup = (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
    )
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target in view_tup
    ]
    for view in candidates:
        inp = view.args[0]
        target_shape = view.args[1]
        inp_shape = get_node_shape(inp)
        if inp_shape is not None:
            if target_shape == list(inp_shape):
                view.replace_all_uses_with(inp)
                graph.erase_node(view)
                changed = True
    if changed:
        graph.lint() # 验证图有效性
        graph.eliminate_dead_code() # 移除死代码
        log.info("view_fold_pass0 pass works")


@register_post_pass()
def view_fold_pass1(graph) -> None:
    changed = False
    # 训练时 此 pass 可能不适用
    view_tup = (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
    )

    _view_like_ops = (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.unsqueeze.default,
    )

    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target in view_tup
    ]
    for view in candidates:
        inp = view.args[0]
        if (
            isinstance(inp, fx.Node)
            and inp.op == "call_function"
            and inp.target in _view_like_ops
        ):
            view.replace_input_with(inp, inp.args[0])
            changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("view_fold_pass1 pass works")
import torch
from .register_custom_pass import register_post_pass
from ..utils.check_op_util import check_mul_op, check_view, check_act_op, check_add_op, check_sub_op, check_div_op
from ...config import log
from ..utils.get_binary_fold_result import get_node_shape


def check_support_op(user):
    return check_add_op(user) or check_sub_op(user) or check_mul_op(user) or check_div_op(user)


@register_post_pass()
def fold_sink_view(graph: torch.fx.Graph) -> None:
    changed = False
    for node in reversed(graph.nodes):
        if not check_view(node):
            continue
        if len(node.users) != 1:
            continue
        user = list(node.users)[0]
        if check_act_op(user)[0]:
            with graph.inserting_before(user):
                new_act = graph.create_node(
                    op="call_function",
                    target=user.target,
                    args=(node.args[0],),
                    name=user.name + "_replacement",
                )
                new_act_view = graph.create_node(
                    op="call_function",
                    target=node.target,
                    args=(new_act, node.args[1]),
                    name=node.name + "_replacement",
                )
            user.replace_all_uses_with(new_act_view)
            graph.erase_node(user)
            changed = True
        elif check_support_op(user):
            if user.args[0] is node:
                other_node = user.args[1]
            else:
                other_node = user.args[0]
            if isinstance(other_node, float) or isinstance(other_node, int):
                other_shape = []
            else:
                other_shape = get_node_shape(other_node)
            result_shape = get_node_shape(user)
            view_shape = get_node_shape(node)
            orig_shape = get_node_shape(node.args[0])
            if other_shape is not None and result_shape is not None and view_shape is not None and orig_shape is not None:
                no_broadcast_dims = min(len(other_shape), len(orig_shape))
                # Only if the result shape is the same as the view shape, and the bias-ed part get unchanged
                if result_shape == view_shape and (
                    len(other_shape) == 0 or orig_shape[-no_broadcast_dims:] == view_shape[-no_broadcast_dims:]
                ):
                    with graph.inserting_before(user):
                        new_add = graph.create_node(
                            op="call_function",
                            target=user.target,
                            args=(node.args[0], other_node),
                            name=user.name + "_replacement",
                        )
                        new_add_view = graph.create_node(
                            op="call_function",
                            target=node.target,
                            args=(new_add, node.args[1]),
                            name=node.name + "_replacement",
                        )
                    user.replace_all_uses_with(new_add_view)
                    graph.erase_node(user)
                    changed = True
    if changed:
        graph.lint() # 验证图有效性
        graph.eliminate_dead_code() # 移除死代码
        log.info("fold_sink_view pass works")
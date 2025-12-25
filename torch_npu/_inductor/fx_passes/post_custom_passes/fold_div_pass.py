import torch
from .register_custom_pass import register_post_pass
from ..utils.check_op_util import is_one_like, check_op
from ..utils.get_binary_fold_result import get_binary_fold_result
from ...config import log


@register_post_pass()
def fold_div(graph: torch.fx.Graph) -> None:
    changed = False
    for div in reversed(graph.nodes):
        if not check_op(div, torch.ops.aten.div.Tensor) and not check_op(div, torch.ops.aten.div.Scalar):
            continue
        inp0 = div.args[0]
        inp1 = div.args[1]
        target_val = None
        is_match = False
        if is_one_like(inp1):
            is_match = True
            target_val = inp0

        if is_match:
            with graph.inserting_before(div):
                fold_res = get_binary_fold_result(graph, target_val, div.meta)
            if fold_res is not None:
                div.replace_all_uses_with(fold_res)
                graph.erase_node(div)
                changed = True

    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("fold_div pass works")
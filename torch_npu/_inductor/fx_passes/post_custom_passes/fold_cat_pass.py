import logging
import torch
import torch.fx
from .register_custom_pass import register_post_pass

from ..utils.check_op_util import check_cat_op
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_cat(graph: torch.fx.Graph) -> None:
    changed = False
    for node in reversed(graph.nodes):
        is_cat, cat_axis = check_cat_op(node)
        if not is_cat:
            continue
        if node.meta == {} or 'val' not in node.meta:
            continue
        if cat_axis == len(node.meta["val"].shape) - 1:
            cat_axis = -1
        cat_input = []
        foldable = False
        for inp in node.args[0]:
            is_input_cat, input_cat_axis = check_cat_op(inp)
            if is_input_cat:
                if input_cat_axis == len(inp.meta["val"].shape) - 1:
                    input_cat_axis = -1
                if len(inp.users) == 1 and cat_axis == input_cat_axis:
                    cat_input += inp.args[0]
                    foldable = True
                else:
                    cat_input.append(inp)
            else:
                cat_input.append(inp)
        if foldable:
            with graph.inserting_before(node):
                concat_node = graph.create_node(
                    op="call_function",
                    target=torch.ops.aten.cat.default,
                    args=(cat_input, cat_axis),
                    name=node.name + "_1",
                )
            node.replace_all_uses_with(concat_node)
            graph.erase_node(node)
            changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_cat pass works")
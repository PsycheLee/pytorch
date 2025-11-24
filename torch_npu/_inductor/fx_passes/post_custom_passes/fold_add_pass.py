import logging
import torch
import torch.fx

from .register_custom_pass import register_post_pass
from ..utils.check_op_util import is_zero_like, check_op
from ..utils.get_binary_fold_result import get_binary_fold_result
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_add(graph: torch.fx.Graph) -> None:
    changed = False
    for add in reversed(graph.nodes):
        if not check_op(add, torch.ops.aten.add.Tensor) and not check_op(add, torch.ops.aten.add.Scalar):
            continue
        inp0 = add.args[0]
        inp1 = add.args[1]
        target_val = None
        is_match = False
        if is_zero_like(inp0):
            is_match = True
            target_val = inp1
        elif is_zero_like(inp1):
            is_match = True
            target_val = inp0

        if is_match:
            with graph.inserting_before(add):
                fold_res = get_binary_fold_result(graph, target_val, add.meta)

            if fold_res is not None:
                add.replace_all_uses_with(fold_res)
                graph.erase_node(add)
                changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_add pass works")
        
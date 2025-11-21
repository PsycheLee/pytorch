import logging
import torch
import torch.fx as fx
from .register_custom_pass import register_post_pass
from ..utils.check_op_util import is_zero_like
from ..utils.get_binary_fold_result import get_binary_fold_result
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_sub(graph: torch.fx.Graph) -> None:
    changed = False
    sub_tup = (torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar)
    rsub_tup = (torch.ops.aten.rsub.Tensor, torch.ops.aten.rsub.Scalar)

    for sub in reversed(graph.nodes):
        if sub.op != "call_function" or sub.target not in (sub_tup + rsub_tup):
            continue
        inp0 = sub.args[0]
        inp1 = sub.args[1]
        target_val = None
        is_match = False
        if sub.target in sub_tup and is_zero_like(inp1):
            is_match = True
            target_val = inp0
        elif sub.target in rsub_tup and is_zero_like(inp0):
            is_match = True
            target_val = inp1

        if is_match:
            with graph.inserting_before(sub):
                fold_res = get_binary_fold_result(graph, target_val, sub.meta)

            if fold_res is not None:
                sub.replace_all_uses_with(fold_res)
                graph.erase_node(sub)
                changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_sub pass works")
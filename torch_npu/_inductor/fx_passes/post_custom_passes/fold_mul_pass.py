import logging
import torch

from .register_custom_pass import register_post_pass
from ..utils.check_op_util import check_op, is_one_like
from ..utils.get_binary_fold_result import get_binary_fold_result
from ...config import log

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_mul(graph: torch.fx.Graph) -> None:
    changed = False
    for mul in reversed(graph.nodes):
        if not check_op(mul, torch.ops.aten.mul.Tensor) and not check_op(mul, torch.ops.aten.mul.Scalar):
            continue
        inp0 = mul.args[0]
        inp1 = mul.args[1]
        target_val = None
        is_match = False
        if is_one_like(inp0):
            is_match = True
            target_val = inp1
        elif is_one_like(inp1):
            is_match = True
            target_val = inp0

        if is_match:
            with graph.inserting_before(mul):
                fold_res = get_binary_fold_result(graph, target_val, mul.meta)

            if fold_res is not None:
                mul.replace_all_uses_with(fold_res)
                graph.erase_node(mul)
                changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_mul pass works")
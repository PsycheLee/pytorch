import logging
import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef
from .register_custom_pass import register_post_pass
from ..utils.check_op_util import is_zero_like, is_one_like, check_where_op
from ..utils.get_binary_fold_result import get_binary_fold_result
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_where(graph: torch.fx.Graph) -> None:
    changed = False

    for where in reversed(graph.nodes):
        if not check_where_op(where):
            continue
        inp = where.args[1]
        other = where.args[2]
        if (
            (inp == other)
            or (is_one_like(inp) and is_one_like(other))
            or (is_zero_like(inp) and is_zero_like(other))
        ):
            with graph.inserting_before(where):
                res = get_binary_fold_result(graph, inp, where.meta)

            if res is not None:
                where.replace_all_uses_with(res)
                graph.erase_node(where)
                changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_where pass works")
import logging
import torch
import torch.fx as fx
from .register_custom_pass import register_post_pass
from ..utils.check_op_util import check_squeeze_op, check_unsqueeze_op
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_squeeze(graph: torch.fx.Graph) -> None:
    changed = False
    for node in reversed(graph.nodes):
        if not check_squeeze_op(node):
            continue
        prev = node.args[0]
        if len(prev.users) > 1:
            continue
        # case1: squeeze → squeeze
        if check_squeeze_op(prev):
            if len(node.args) == 1:
                node.replace_input_with(prev, prev.args[0])
                changed = True
            elif len(prev.args) == 1:
                node.replace_all_uses_with(prev)
                graph.erase_node(node)
                changed = True
        # case2: squeeze → unsqueeze
        elif check_unsqueeze_op(prev):
            if len(node.args) == 1:
                node.replace_input_with(prev, prev.args[0])
                changed = True
            elif match(prev.args[1], node.args[1]):
                node.replace_all_uses_with(prev.args[0])
                changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_squeeze pass works")


def match(a, b):
    return a == b if isinstance(b, int) else (len(b) == 1 and a in b)
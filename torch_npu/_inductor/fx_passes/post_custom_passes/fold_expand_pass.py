import logging
import torch
import torch.fx

from .register_custom_pass import register_post_pass
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_expend(graph: torch.fx.Graph) -> None:
    changed = False
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.expand.default
    ]

    def _same_shape(org_shape, target_shape) -> bool:
        if len(org_shape) != len(target_shape):
            return False
        for os, ts in zip(org_shape, target_shape):
            if os != ts and ts != -1:
                return False
        return True

    for expand in candidates:
        inp = expand.args[0]
        target_shape = expand.args[1]
        input_tensor = inp.meta.get('val')
        if input_tensor is None:
            continue
        org_shape = list(inp.meta["val"].shape)
        if _same_shape(org_shape, target_shape):
            expand.replace_all_uses_with(inp)
            graph.erase_node(expand)
            changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_expend pass works")
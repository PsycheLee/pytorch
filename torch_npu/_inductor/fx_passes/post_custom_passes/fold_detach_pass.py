import logging
import torch

from .register_custom_pass import register_post_pass


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_detach(graph: torch.fx.Graph) -> None:
    changed = False
    candidates = []
    for node in graph.nodes:
        if (
                node.op == "call_function"
                and node.target == torch.ops.aten.detach.default
        ):
            candidates.append(node)
    for detach in candidates:
        inp = detach.args[0]
        changed = True
        detach.replace_all_uses_with(inp)
        graph.erase_node(detach)

    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
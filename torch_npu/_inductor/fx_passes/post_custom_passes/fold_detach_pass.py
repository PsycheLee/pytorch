import torch
from .register_custom_pass import register_post_pass
from ...config import log


@register_post_pass()
def fold_detach(graph: torch.fx.Graph) -> None:
    changed = False
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.detach.default
    ]
    for detach in candidates:
        inp = detach.args[0]
        detach.replace_all_uses_with(inp)
        graph.erase_node(detach)
        changed = True

    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("fold_detach pass works")
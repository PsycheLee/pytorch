import torch
import torch.fx
from .register_custom_pass import register_post_pass
from ...config import log
from ..utils.get_binary_fold_result import get_node_unique_id, has_storage_or_layout


@register_post_pass()
def fold_clone(graph: torch.fx.Graph) -> None:
    changed = False
    output_node: fx.Node = list(graph.nodes)[-1]
    if output_node != "output":
        return
    output_storages = set()
    for n in output_node.all_input_nodes:
        identity = get_node_unique_id(n)
        if identity is not None:
            output_storages.add(identity)
    if not output_storages:
        return

    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.clone.default
        and has_storage_or_layout(node)
        and get_node_unique_id(node) not in output_storages
    ]
    for clone in candidates:
        inp = clone.args[0]
        if "tensor_meta" not in inp.meta:
            continue
        org_memoryformat = inp.meta['tensor_meta'].memory_format
        target_memoryformat = (
            clone.kwargs['memory_format']
            if 'memory_format' in clone.kwargs
            else org_memoryformat
        )
        if org_memoryformat == target_memoryformat:
            clone.replace_all_uses_with(inp)
            graph.erase_node(clone)
            changed = True
    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("fold_clone pass works")
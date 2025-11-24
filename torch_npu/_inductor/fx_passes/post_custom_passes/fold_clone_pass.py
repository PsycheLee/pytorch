import logging
import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef

from .register_custom_pass import register_post_pass
from ..utils.fx_check_utils import has_storage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_clone(graph: torch.fx.Graph) -> None:
    changed = False
    output_node: fx.Node = list(graph.nodes)[-1]
    if output_node.op != "output":
        return
    output_storages = {
        StorageWeakRef(n.meta["val"].untyped_storage())
        for n in output_node.all_input_nodes
        if has_storage(n)
    }

    candidates = [node for node in graph.nodes if is_candidate_node(node, output_storages)]

    def _is_alias_of_output(node, output_storages):
        return StorageWeakRef(node.meta["val"].untyped_storage()) in output_storages

    for clone in candidates:
        inp = clone.args[0]
        if "tensor_meta" not in inp.meta:
            continue
        org_memoryformat = inp.meta["tensor_meta"].memory_format
        target_memoryformat = (
            clone.kwargs["memory_format"]
            if "memory_format" in clone.kwargs
            else org_memoryformat
        )
        if org_memoryformat == target_memoryformat:
            changed = True
            clone.replace_all_uses_with(inp)
            graph.erase_node(clone)
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码


def get_storage_weakref(node):
    try:
        val = node.meta["val"]
        storage = val.untyped_storage()
        return StorageWeakRef(storage)
    except (KeyError, AttributeError, RuntimeError):
        return None


def is_candidate_node(node, output_storages):
    if (
        node.op != "call_function"
        or node.target != torch.ops.aten.clone.default
        or not has_storage(node)
    ):
        return False

    storage_ref = get_storage_weakref(node)
    if storage_ref is None:
        return False

    return storage_ref not in output_storages
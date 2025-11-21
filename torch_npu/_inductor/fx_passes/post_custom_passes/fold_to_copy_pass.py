import logging
import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef
from .register_custom_pass import register_post_pass
from ..utils.fx_check_utils import has_storage
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_to_copy(graph: torch.fx.Graph) -> None:
    changed = False

    output_node: fx.Node = list(graph.nodes)[-1]
    if output_node.op != "output":
        return
    output_storages = {
        StorageWeakRef(n.meta["val"].untyped_storage())
        for n in output_node.all_input_nodes
        if has_storage(n)
    }

    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten._to_copy.default
        and has_storage(node)
        and StorageWeakRef(node.meta["val"].untyped_storage())
        not in output_storages
    ]

    def _useless_to_copy(copy: fx.Node) -> bool:
        inp = copy.args[0]
        if "val" not in inp.meta or "val" not in copy.meta:
            return False
        if inp.meta["val"].dtype != copy.meta["val"].dtype:
            return False
        if "layout" in copy.kwargs:
            return False

        if inp.meta["val"].device != copy.meta["val"].device:
            return False
        if "pin_memory" in copy.kwargs or "non_blocking" in copy.kwargs:
            return False
        if "memory_format" in copy.kwargs:
            return (
                "tensor_meta" in inp.meta
                and "tensor_meta" in copy.meta
                and inp.meta["tensor_meta"].memory_format
                == copy.meta["tensor_meta"].memory_format
            )
        return True

    for _to_copy in candidates:
        if _useless_to_copy(_to_copy):
            _to_copy.replace_all_uses_with(_to_copy.args[0])
            graph.erase_node(_to_copy)
            changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_to_copy pass works")
import torch
import torch.fx as fx
from .register_custom_pass import register_post_pass
from ..utils.fx_check_utils import has_storage
from ...config import log
from ..utils.get_binary_fold_result import get_node_unique_id, has_storage_or_layout, get_node_meta


@register_post_pass()
def fold_to_copy(graph: torch.fx.Graph) -> None:
    changed = False
    output_node: fx.Node = list(graph.nodes)[-1]
    if output_node.op != "output":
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
        and node.target == torch.ops.aten._to_copy.default
        and has_storage_or_layout(node)
        and get_node_unique_id(node) not in output_storages
    ]

    def _useless_to_copy(copy: fx.Node) -> bool:
        inp = copy.args[0]
        copy_meta = get_node_meta(copy)
        in_meta = get_node_meta(inp)
        if copy_meta is None or in_meta is None:
            return False
        if in_meta.dtype != copy_meta.dtype:
            return False
        if "layout" in copy.kwargs:
            return False

        if hasattr(copy_meta, "device") and hasattr(in_meta, "device"):
            if in_meta.device != copy_meta.device:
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
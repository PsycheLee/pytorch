import logging
import torch
import torch.fx as fx
from .register_custom_pass import register_post_pass
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
MAX_INT64 = 9223372036854775807


@register_post_pass
def fold_slice(graph: torch.fx.Graph) -> None:
    changed = False
    for node in graph.nodes:
        if node.op != "call_function":
            continue

        if node.target == torch.ops.aten.slice.Tensor:
            if _fold_slice(node, graph):
                changed = True
                logger.info(f"FoldSliceLike: Folded slice node {node.name}")
        elif node.target == torch.ops.aten.slice_scatter.default:
            if _fold_slice_scatter(node, graph):
                logger.info(f"FoldSliceLike: Folded slice_scatter node {node.name}")
                changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_slice pass works")


def _fold_slice(node: fx.Node, graph: torch.fx.Graph) -> bool:
    if len(node.args) < 4:
        return False
    src_node, dim, start, end = node.args[0], node.args[1], node.args[2], node.args[3]
    
    if not isinstance(start, int) or start != 0:
        return False
    
    if end is not None and end != MAX_INT64:
        return False

    if "val" not in src_node.meta or "val" not in node.meta:
        return False

    src_shape = src_node.meta["val"].shape
    if dim >= len(src_shape):
        return False

    if src_shape != node.meta["val"].shape:
        return False
    dim_length = src_shape[dim]
    
    is_full_slice = (
        isinstance(start, int) and start == 0 and
        (end is None or end >= MAX_INT64 or end >= dim_length)
    )

    if is_full_slice:
        node.replace_all_uses_with(src_node)
        graph.erase_node(node)
        return True
    return False


def _fold_slice_scatter(node: fx.Node, graph: torch.fx.Graph) -> bool:
    if len(node.args) < 5:
        return False
    base_node, view_node, dim, start, end = node.args[:5]

    if not all(isinstance(n, fx.Node) and "val" in n.meta for n in [base_node, view_node]):
        return False
    if not isinstance(dim, int) or not isinstance(start, int):
        return False

    base_shape = base_node.meta["val"].shape
    view_shape = view_node.meta["val"].shape

    if base_shape != view_shape:
        return False

    if start != 0:
        return False

    dim_length = view_shape[dim]
    if end != dim_length:
        return False

    node.replace_all_uses_with(view_node)
    graph.erase_node(node)
    return True
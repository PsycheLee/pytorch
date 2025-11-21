import logging
import operator
import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef
import torch

from ..utils.check_ops import check_slice_op, get_shape
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def find_slice_nodes(graph):
    """
    Identifies and groups slice operation nodes in a given graph module.

    Args:
        graph: A graph module containing computation nodes. 

    Returns:
        dict: A dictionary where keys are parent nodes, and values are lists of
              associated slice operation nodes.
    """
    candi_nodes = {}
    for node in graph.nodes:
        if not check_slice_op(node):
            continue
        if not isinstance(node.args[1], int):
            continue
        if not isinstance(node.args[2], int):
            continue
        if not isinstance(node.args[3], int):
            continue

        # slice dim must be lowest dim
        src_node = node.args[0]
        axis = node.args[1]
        if axis != -1:
            dim = len(get_shape(src_node))
            if axis != dim - 1:
                continue

        # Skip slice nodes that are directly connected to the output node.
        if len(node.users) == 1:
            if next(iter(node.users)).target == "output":
                continue
        if node.args[0] not in candi_nodes:
            candi_nodes[node.args[0]] = []
        candi_nodes[node.args[0]].append(node)
    return candi_nodes


# @register_post_pass
def multi_slice_fuse_pass(graph: torch.fx.Graph) -> None:
    changed = False
    candi_nodes = find_slice_nodes(graph)
    for src_node, nodes in candi_nodes.items():
        # grouped by output_len
        if len(nodes) < 2:
            continue
        stride = []
        end_indices = []
        start_indices = []
        replace_n = []
        for n in nodes:
            end_indices.append(n.args[3])   
            start_indices.append(n.args[2])
            replace_n.append(n)
            stride.append(n.args[4] if len(n.args) > 4 else 1)
        
        if any(end_indices[x] - start_indices[x] > 1023 for x in range(len(end_indices))): # 1023 当前tl.slice 语义 只支持到1023
            continue
        with graph.inserting_before(replace_n[0]):
            new_node = graph.create_node(
                op="call_function",
                target=torch.ops.aten.multi_slice,
                args=(src_node, -1, start_indices, end_indices, stride),
                name=replace_n[0].name + "_replace"
            )
        # TODO: put in to fused_slice_module
        for idx, n in enumerate(replace_n):
            with graph.inserting_before(n):
                new_n = graph.call_function(
                    operator.getitem,
                    args=(new_node, idx),
                )
            n.replace_all_uses_with(new_n)
            graph.erase_node(n)
        changed = True
    if changed:
        # 重新计算图以消除冗余节点（可选）
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()
        log.info("multi_slice_fuse_pass pass works")
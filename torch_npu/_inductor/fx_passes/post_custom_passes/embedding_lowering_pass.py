import torch
import torch.fx

from .register_custom_pass import register_post_pass
from ...config import log
# This pass is simple, will update latter
view_opertions = {'view', 'slice', 'constant_pad', 'clone', 'mul'}


def is_view_opertion(node):
    for op in view_opertions:
        if op in node.name:
            return True
    return False


def have_matmul_after_view_operation(node):
    if 'mm' in node.name:
        return True
    if not is_view_opertion(node):
        return False
    for child in node.users:
        if have_matmul_after_view_operation(child):
            return True
    return False


# 1. fused operations in indices
# 2. later operation is not pointwise operation and can't fusion
def is_single_embedding_pattern(embedding_node):
    if embedding_node.args[0].op != 'placeholder' or 'where' in embedding_node.args[1].name:
        return True
    no_operation_for_table = embedding_node.args[0].op == 'placeholder'

    no_fusion_after_embedding = False
    for child in embedding_node.users:
        if 'mm' in child.name:
            no_fusion_after_embedding = True
        elif is_view_opertion(child):
            no_fusion_after_embedding = have_matmul_after_view_operation(child)
        if no_fusion_after_embedding:
            break
    return no_operation_for_table and no_fusion_after_embedding


def fetch_single_embedding_pattern(graph: torch.fx.Graph):
    patterns = []
    for node in graph.nodes:
        if node.op == 'call_function' and node.target == torch.ops.aten.embedding.default:
            if is_single_embedding_pattern(node):
                patterns.append(node)
    return patterns


@register_post_pass
def embedding_filter_pass(graph: torch.fx.Graph) -> None:
    changed = False
    patterns = fetch_single_embedding_pattern(graph)
    for pattern in patterns:
        pattern.meta['skip_lowering'] = True
        changed = True
    graph.lint()
    graph.eliminate_dead_code()
    if changed:
        log.info("embedding_filter_pass pass works")
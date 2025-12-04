import logging
import operator
from types import SimpleNamespace
import torch
import torch.fx
from torch.fx import GraphModule, Node
from torch.fx.passes.shape_prop import ShapeProp
import torch._inductor.fx_passes.pre_grad as pre_grad
from torch._inductor import config
from .register_custom_pass import register_pre_pass
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def is_loop_pattern(graph: torch.fx.Graph):
    patterns = []
    current_pattern = []
    cat_node = None
    first_sum_node = None
    for node in graph.nodes:
        if node.op == 'call_function' and node.target == operator.getitem:
            if len(node.args) == 2 and isinstance(node.args[1], tuple):
                slices = node.args[1]
                if len(slices) == 2 and isinstance(slices[1], slice):
                    slice_node = node
                    emb_users = [u for u in slice_node.users if u.op == 'call_function' and u.target == torch.nn.functional.embedding]
                    if emb_users:
                        emb_node = emb_users[0]
                        sum_users = [u for u in emb_node.users if u.op == 'call_function' and u.target == torch.sum]
                        if sum_users:
                            sum_node = sum_users[0]
                            first_sum_node = sum_node if first_sum_node is None else first_sum_node
                            current_pattern.append((slice_node, emb_node, sum_node))
        elif node.op == 'call_function' and node.target == torch.cat and node.args[0][0] == first_sum_node:
            cat_node = node
            if current_pattern:
                patterns.append(current_pattern)
                current_pattern = []
            break
    if current_pattern:
        patterns.append(current_pattern)
    return patterns, cat_node


@register_pre_pass
def fold_loop_pass(graph: torch.fx.Graph) -> None:
    changed = False
    patterns, cat_node = is_loop_pattern(graph)
    if cat_node is None or not patterns:
        return
    for pattern in patterns:
        if len(pattern) < 2:
            continue
        first_slice_node = pattern[0][0]
        feat_ids = first_slice_node.args[0]
        group_size = 20

        first_emb_node = pattern[0][1]
        weight = first_emb_node.args[1]
        embedding_kwargs = first_emb_node.kwargs

        with graph.inserting_before(first_slice_node):
            batch_size_node = graph.call_function(
                lambda feat_ids: feat_ids.size(0),
                args=(feat_ids,)
            )
            field_size_node = graph.call_function(
                lambda feat_ids: feat_ids.size(1),
                args=(feat_ids,)
            )

            num_groups_node = graph.call_function(
                torch.ops.aten.floor_divide,
                (graph.call_function(torch.add, (field_size_node, group_size - 1)), group_size)
            )
            padded_field_size_node = graph.call_function(torch.mul, (num_groups_node, group_size))
            pad_size_node = graph.call_function(torch.sub, (padded_field_size_node, field_size_node))

            pad_tuple_node = (0, pad_size_node)

            pad_node = graph.call_function(
                torch.nn.functional.pad,
                args=(feat_ids, pad_tuple_node),
                kwargs={'value': 0}
            )
            input_to_reshape = pad_node

            reshape_node = graph.call_method(
                'view',
                args=(input_to_reshape, -1, num_groups_node, group_size)
            )

            emb_node = graph.call_function(
                torch.nn.functional.embedding,
                args=(reshape_node, weight),
                kwargs=embedding_kwargs
            )

            sum_node = graph.call_function(
                torch.sum,
                args=(emb_node,),
                kwargs={'dim': 2}
            )
            emb_dim_node = graph.call_function(
                lambda weight: weight.size(1),
                args=(weight,)
            )

            flat_dim_node = graph.call_function(torch.mul, args=(num_groups_node, emb_dim_node))

            view_node = graph.call_method(
                'view',
                args=(sum_node, -1, flat_dim_node)
            )
        if cat_node:
            cat_node.replace_all_uses_with(view_node)
            graph.erase_node(cat_node)
            for slice_node, emb_node, sum_node in reversed(pattern):
                for node in [sum_node, emb_node, slice_node]:
                    graph.erase_node(node)
            changed = True
    graph.lint()
    graph.eliminate_dead_code()
    if changed:
        log.info("fold_loop_pass pass works")
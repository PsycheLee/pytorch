import logging
import operator
from types import SimpleNamespace
import torch
import torch.fx as fx
from torch.fx.passes.shape_prop import ShapeProp
import torch._inductor.fx_passes.pre_grad as pre_grad
from torch._inductor import config
from .register_custom_pass import register_pre_pass
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_slice_dim(slice_args, cat_dim):
    """Determine the dimension the slice operates on, relative to cat_dim."""
    if not isinstance(slice_args, tuple) or len(slice_args) < 2:
        return None
    input_rank = len(slice_args)
    normalized_cat_dim = cat_dim if cat_dim >= 0 else input_rank + cat_dim
    for i, sl in enumerate(slice_args):
        if sl is None:
            return None
        if hasattr(sl, 'start') and hasattr(sl, 'stop') and hasattr(sl, 'step'):
            is_slice = isinstance(sl, slice)
            has_bound = sl.start is not None or sl.stop is not None
            has_nontrivial_step = sl.step not in (1, None)
            if is_slice and (has_bound or has_nontrivial_step):
                return i
    return None


@register_pre_pass
def cat_slice_cat_fold_pass(graph: torch.fx.Graph) -> None:
    changed = False
    for node in reversed(list(graph.nodes)):
        if node.op != 'call_function' or node.target not in (torch.cat, torch.concat):
            continue
        cat2_node = node
        cat2_inputs = cat2_node.args[0]
        cat2_dim = cat2_node.kwargs.get('dim', -1)
        tensor_meta2 = cat2_node.meta.get("example_value")
        if tensor_meta2 is None or not hasattr(tensor_meta2, "size") or not hasattr(tensor_meta2, "dim"):
            continue 
        cat2_rank = tensor_meta2.dim()
        cat2_shape = tensor_meta2.size()
        cat2_dim = cat2_dim + cat2_rank if cat2_dim == -1 else cat2_dim
        all_slices = True
        slice_inputs = []
        slice_ranges = []
        for inp in cat2_inputs:
            if inp.op != 'call_function' or inp.target != operator.getitem:
                all_slices = False
                break
            if len(inp.args) < 2 or not isinstance(inp.args[1], tuple):
                all_slices = False
                break
            slice_input = inp.args[0]
            slice_args = inp.args[1]
            slice_dim = get_slice_dim(slice_args, cat2_dim)
            if slice_dim is None or slice_dim != cat2_dim:
                all_slices = False
                break
            slice_ranges.append(slice_args[cat2_dim])
            slice_inputs.append(slice_input)
        if not all_slices:
            continue
        cat1_node = slice_inputs[0]
        if not all(s == cat1_node for s in slice_inputs):
            continue
        if cat1_node.op != 'call_function' or cat1_node.target not in (torch.cat, torch.concat):
            continue
        cat1_inputs = cat1_node.args[0]
        cat1_dim = cat1_node.kwargs.get('dim', -1)
        tensor_meta1 = cat1_node.meta.get("example_value")
        if tensor_meta1 is None or not hasattr(tensor_meta1, "size") or not hasattr(tensor_meta1, "dim"):
            continue 
        cat1_rank = tensor_meta1.dim()
        cat1_shape = tensor_meta1.size()
        cat1_dim = cat1_dim + cat1_rank if cat1_dim == -1 else cat1_dim
        if cat1_dim != cat2_dim or cat1_shape != cat2_shape:
            continue
        sorted_ranges = [
            (sl.start, sl.stop, sl.step)
            for sl in slice_ranges
            if isinstance(sl.start, int) and isinstance(sl.stop, int)
        ]
        ranges_match = True
        expected_start = 0
        for start, stop, step in sorted_ranges:
            if start != expected_start or step not in (1, None):
                ranges_match = False
                break
            expected_start = stop
        ranges_match = ranges_match and len(sorted_ranges) == len(cat1_inputs)

        if not ranges_match:
            continue
        with graph.inserting_before(cat2_node):
            cat2_node.replace_all_uses_with(cat1_node)
        graph.erase_node(cat2_node)
        for slice_node in cat2_inputs:
            graph.erase_node(slice_node)
        changed = True

        graph.eliminate_dead_code()
        graph.lint()
        if changed:
            log.info("cat_slice_cat_fold_pass pass works")
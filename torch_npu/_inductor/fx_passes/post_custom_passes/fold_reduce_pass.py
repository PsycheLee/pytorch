import logging
from typing import List
import torch
import torch.fx as fx

from .register_custom_pass import register_post_pass
from ..utils.check_op_util import get_input_node, get_input_kw_node
from ...config import log

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
reduce_tup = (torch.ops.aten.sum.dim_IntList,)


@register_post_pass
def fold_reduce(graph: torch.fx.Graph) -> None:
    changed = False
    candidates = [node for node in graph.nodes if node.op == "call_function" and node.target in reduce_tup]

    for reduce in reversed(candidates):
        inp = get_input_node(reduce, 0)
        shape = inp.meta["val"].shape
        dims = get_input_kw_node(reduce, "dim") or list(range(len(shape)))
        if not isinstance(dims, list):
            dims = [dims]
        keep_dim = get_input_kw_node(reduce, "keepdim") or False
        if all([shape[dim] == 1 for dim in dims]):
            with graph.inserting_before(reduce):
                fold_res = _get_fold_result(graph, inp, dims, keep_dim)
                if not fold_res:
                    reduce.replace_all_uses_with(fold_res)
                    graph.erase_node(reduce)
                    changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_reduce pass works")

    
def _get_fold_result(graph: torch.fx.Graph, src, dims: List[int], keep_dim: bool) -> fx.Node:
    # 检查 src 是否被原地操作引用
    for user in src.users:
        if user.op == "call_function" and user.target in [torch.ops.aten.add_.Tensor, torch.ops.aten.add_.Scalar, torch.ops.aten.copy_.default]:
            return None
    if keep_dim:
        return src
    else:
        view = graph.call_function(
            torch.ops.aten.squeeze.dims,
            args=(
                src,
                dims,
            ),
        )
        return view
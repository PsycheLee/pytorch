import logging
import torch
import torch.fx as fx
from .register_custom_pass import register_post_pass
from ..utils.check_op_util import get_input_node, get_input_kw_node

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@register_post_pass
def fold_stack(graph: torch.fx.Graph) -> None:
    changed = False
    for node in list(graph.nodes):
        # 情况1：真正的 stack
        if node.op == "call_function" and node.target == torch.ops.aten.stack.default:
            inps = list(node.args[0])
            if len(inps) == 1:
                dim = node.kwargs.get("dim", 0)
                with graph.inserting_before(node):
                    unsq = graph.call_function(torch.ops.aten.unsqueeze.default, args=(inps[0], dim))
                node.replace_all_uses_with(unsq)
                graph.erase_node(node)
                changed = True

        # 情况2：伪 stack 模式（unsqueeze → expand → clone）
        elif (
            node.op == "call_function"
            and node.target == torch.ops.aten.clone.default
            and len(node.args) == 1
        ):
            expand = node.args[0]
            if expand.op == "call_function" and expand.target == torch.ops.aten.expand.default:
                unsq = expand.args[0]
                if unsq.op == "call_function" and unsq.target == torch.ops.aten.unsqueeze.default:
                    expand_shape = expand.args[1]
                    unsq_dim = unsq.args[1]
                    # 检查 expand 是复制 N 份输入（第一维>1）
                    if isinstance(expand_shape, (list, tuple)) and expand_shape[0] > 1:
                        with graph.inserting_before(node):
                            new_unsq = graph.call_function(
                                torch.ops.aten.unsqueeze.default, args=(unsq.args[0], unsq_dim)
                            )
                        node.replace_all_uses_with(new_unsq)
                        graph.erase_node(node)
                        graph.erase_node(expand)
                        graph.erase_node(unsq)
                        changed = True
    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码


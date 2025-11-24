import operator
import logging
import torch
import torch.fx
from torch.fx import GraphModule, Node
from torch.fx.passes.shape_prop import ShapeProp
from .register_custom_pass import register_pre_pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_pad_dim_and_size(pad, input_shape):
    """
    从 pad 参数和输入张量形状中提取填充的维度和填充量。
    Args:
        pad: 填充参数列表，例如 [0, 0, 0, max_seq_len]。
        input_shape: 输入张量的形状，例如 [128, 50, 128]。
    Returns:
        pad_dim: 填充的维度索引（从 0 开始）。
        pad_size: 右侧填充量。
    """
    N = len(input_shape)  # 张量维度数
    pad_dim = None
    pad_size = 0
    for i in range(len(pad) // 2):
        left, right = pad[2 * i], pad[2 * i + 1]
        if not isinstance(left, int) or not isinstance(right, int):
            return None, 0
        dim = N - 1 - i  # 从后向前映射维度
        if left == 0 and right > 0:
            if pad_dim is not None:
                return None, 0  # 多个维度填充，复杂情况，跳过
            pad_dim = dim
            pad_size = right
        elif left != 0 or right != 0:
            return None, 0  # 复杂填充，跳过
    return pad_dim, pad_size


@register_pre_pass
def pad_slice_fold(graph: torch.fx.Graph) -> None:
    # padding -> slice
    change = False
    for node in reversed(list(graph.nodes)):
        # 检查是否为 linear 节点
        if node.op != "call_function" or node.target != torch._C._nn.pad:
            continue
        # 获取 pad 节点的输入和参数
        input_tensor = node.args[0]
        pad = node.args[1]  # 填充参数，例如 [0, 0, 0, max_seq_len]
        # value = node.args[2] if len(node.args) > 2 else 0.0  # 填充值，默认 0.0
        # 检查 pad 是否只在特定维度填充
        # 计算填充维度和填充量
        tensor_meta = input_tensor.meta.get("example_value")
        if tensor_meta is None or not hasattr(tensor_meta, "shape"):
            continue
        input_shape = tensor_meta.shape
        pad_dim, pad_size = get_pad_dim_and_size(pad, input_shape)

        if pad_dim is None or pad_size is None:
            continue
        # 查找 pad 节点的消费者（后续节点）
        # 检查所有下游 slice 节点
        all_slices_valid = True
        slice_nodes = []
        for user in node.users:
            if user.op == "call_function" and user.target == operator.getitem:
                start = user.args[1][pad_dim].start
                end = user.args[1][pad_dim].stop
                step = user.args[1][pad_dim].step
                slice_start = start if isinstance(start, int) else 0 # 切片起始
                slice_end = end if isinstance(end, int) else 0 # 切片结束
                slice_step = step if isinstance(step, int) else 0
                # 检查是否在维度上发生的切片，且切片范围不包含填充部分
                if (
                    slice_step != 0
                    or slice_end > input_shape[pad_dim]
                ):
                    all_slices_valid = False
                    break
                slice_nodes.append((user, (input_tensor, user.args[1])))
            else:
                all_slices_valid = False  # 非 slice 消费者，保留 pad
                break

        # 如果所有 slice 节点都满足条件，替换 pad + slice 为直接 slice
        if all_slices_valid and slice_nodes:
            for user, args in slice_nodes:
                user.args = args
            change = True
            graph.erase_node(node)  # 删除 pad 节点
    if change:
        # 重新计算图以消除冗余节点（可选）
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()
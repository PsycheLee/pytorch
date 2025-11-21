import logging
import torch
from .register_custom_pass import POST_CUSTOME_PASS_REGISTER
from ...config import log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
problematic_view_ir_ops = [
    'aten::view',           # 形状重塑
    'aten::reshape',        # 通用重塑
    'aten::flatten',        # 展平
    'aten::expand',          # 广播
    'aten::squeeze',        # 压缩维度
    'aten::unsqueeze',      # 扩展维度
    'aten::transpose',      # 转置
    'aten::permute',        # 维度重排
    'aten::movedim',        # 移动维度
    'aten::as_strided',     # 步长视图
]

problematic_indexing_ir_ops = [
    'aten::index',          # 高级索引
    'aten::index_select',   # 索引选择
    'aten::gather',         # 聚集操作
    'aten::scatter',        # 分散操作
    'aten::masked_select',  # 掩码选择
    'aten::where',          # 条件选择
]

problematic_slice_ir_ops = [
    'aten::slice',          # 切片操作
    'aten::narrow',         # 窄化操作
    'aten::select',         # 选择操作
    'aten::split',          # 分割
    'aten::chunk',          # 分块
    'aten::tensor_split',   # 张量分割
]


def get_expected_stride(size):
    n = len(size)
    result = [1] * n  # 初始化结果列表，默认值为1
    current_product = 1  # 从末尾开始累积的乘积

    # 从列表末尾开始向前遍历
    for i in range(n - 2, -1, -1):
        current_product *= size[i + 1]  # 将当前元素乘入累积乘积
        result[i] = current_product  # 存储当前累积乘积到结果列表

    return result


def need_continous_transfer(graph: torch.fx.Graph):
    node_list = [node for node in graph.nodes]
    changed = False
    for node in graph.nodes:
        if isinstance(node.target, str) or not hasattr(node.target, 'name'):
            continue
        op_name = node.target.name()
        if op_name != 'aten::expand':
            continue
        
        output_tensor = node.meta.get('val')
        if output_tensor is None or not hasattr(output_tensor, "stride"):
            continue
        output_stride = list(output_tensor.stride())

        for input_node in node.all_input_nodes:
            input_tensor = input_node.meta.get('val')
            if input_tensor is None or not hasattr(input_tensor, "size") or not hasattr(input_tensor, "stride"):
                continue
            input_shape = list(input_tensor.size())
            input_stride = list(input_tensor.stride())
            shape_length = len(input_shape)
            if shape_length > 2 and not input_tensor.is_contiguous() and len(input_stride) != len(set(input_stride)):
                if output_stride == input_stride:
                    print(f"do continous transfer op_name {op_name}, input node is {input_node}")
                    with graph.inserting_after(input_node):
                        new_node = graph.call_function(
                            torch.ops.aten.contiguous.default,
                            args=(input_node,)
                        )
                    input_node.replace_all_uses_with(new_node)
                    new_node.replace_input_with(new_node, input_node)
                    changed = True
                    break

    graph.lint()
    graph.eliminate_dead_code()
    if changed:
        log.info("linear_mem_pass pass works")

def linear_mem_pass(graph: torch.fx.Graph) -> None:
    need_continous_transfer(graph)

POST_CUSTOME_PASS_REGISTER.insert(0, linear_mem_pass)


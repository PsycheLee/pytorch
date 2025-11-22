import torch
from .register_custom_pass import register_post_pass


# ---- 1. 获取tensor_meta----
def _get_tensor_meta(node):
    return node.meta.get("tensor_meta", None)


# ---- 2. 主优化函数 ----
@register_post_pass
def remove_redundant_view_like_ops(graph: torch.fx.Graph):
    """
    消除那些仅改变表示但不改变 shape 且 stride 连续的无效中间算子。
    要求已运行 ShapeProp 以填充 tensor_meta。
    """
    changed = False

    while True:
        any_removed = False
        nodes = list(graph.nodes)
        for node in nodes:
            # 匹配 view/reshape 节点（call_function aten.view.default / aten.reshape.default）
            if node.op != "call_function":
                continue
            if node.target not in (torch.ops.aten.view.default, torch.ops.aten.reshape.default):
                continue

            view_node = node

            # 首个张量输入（通常是 embedding）
            if not view_node.args:
                continue
            first_arg = view_node.args[0]
            if not isinstance(first_arg, torch.fx.Node):
                continue

            # 查找 view_node 的用户中是否有 squeeze.dim 节点
            # 注意：可能有多个用户，我们只处理那些直接对 view 做 squeeze 的节点
            users = list(view_node.users)
            for user in users:
                if user.op != "call_function" or user.target != torch.ops.aten.squeeze.dim:
                    continue
                squeeze_node = user

                # 要求 squeeze 的第一个参数是 view_node
                if not squeeze_node.args:
                    continue
                if squeeze_node.args[0] is not view_node:
                    continue

                # 需要 tensor_meta（安全判断）
                in_meta = safe_get_tensor_meta(first_arg, "view input")           # view 的输入 tensor_meta
                squeeze_out_meta = safe_get_tensor_meta(squeeze_node, "squeeze output")  # squeeze 的输出 tensor_meta
                view_out_meta = safe_get_tensor_meta(view_node, "view output")     # view 的输出 meta

                # 如果没有 meta，保守跳过（避免误删）
                if in_meta is None or squeeze_out_meta is None:
                    # 还可以尝试做结构化检查（在没有 meta 的极端情况），
                    # 但为安全性我们选择跳过
                    continue

                # 安全判定：输入的 shape 与 squeeze 的输出 shape 一致 —— 说明 view+squeeze 等价于输入
                # （例如 embedding (128,64) -> view -> squeeze -> (128,64)）
                if tuple(in_meta.shape) != tuple(squeeze_out_meta.shape):
                    continue

                # 另外，检查 dtype 一致
                if in_meta.dtype != squeeze_out_meta.dtype:
                    continue

                # 通过以上检查后，我们可以把 squeeze 的所有使用者替换为 view 的输入节点（first_arg）
                squeeze_node.replace_all_uses_with(first_arg)

                # 删除 squeeze node
                graph.erase_node(squeeze_node)

                # 如果 view_node 已无用户，则删除 view_node
                if not list(view_node.users):
                    graph.erase_node(view_node)

                any_removed = True
                changed = True
                # 发现删除后可以立即 break 以重新扫描 nodes（避免并发修改带来的复杂性）
                break

            if any_removed:
                break

        if not any_removed:
            break

    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码


def safe_get_tensor_meta(node, desc: str):
    try:
        meta = _get_tensor_meta(node)
    except Exception as exc:
        raise RuntimeError(f"Failed to get tensor_meta for {desc}") from exc
    if meta is None:
        raise RuntimeError(f"Missing tensor_meta for {desc}")
    return meta
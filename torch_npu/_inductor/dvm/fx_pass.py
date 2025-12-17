import torch
from torch.fx import GraphModule, Node


aten = torch.ops.aten
prims = torch.ops.prims

PROMOTE_TYPE_OP = {
    # ========= Elementwise =========
    aten.add.Tensor: {0, 1},
    aten.sub.Tensor: {0, 1},
    aten.mul.Tensor: {0, 1},
    aten.div.Tensor: {0, 1},

    aten.maximum.default: {0, 1},
    aten.minimum.default: {0, 1},
    # ========= Where =========
    aten.where.default: {0, 1},
}

def insert_sum_fp32_prepost_cast_prims(gm: GraphModule):
    g = gm.graph

    for node in list(g.nodes):
        if node.op != "call_function":
            continue
        if node.target is not torch.ops.aten.sum.default:
            continue

        # sum 输出 dtype（用于决定是否需要后 cast 回去）
        out_val = node.meta.get("val", None)
        if not isinstance(out_val, torch.Tensor):
            continue
        orig_out_dtype = out_val.dtype

        # sum 输入 tensor（一般是 args[0]）
        if not node.args:
            continue
        x = node.args[0]
        if not isinstance(x, Node):
            continue

        in_val = x.meta.get("val", None)
        if not isinstance(in_val, torch.Tensor):
            continue
        in_dtype = in_val.dtype

        # 只处理 “输入不是 fp32”
        if in_dtype == torch.float32:
            continue

        # ---------- 前 cast：x -> fp32 ----------
        with g.inserting_before(node):
            x_fp32 = g.call_function(
                torch.ops.prims.convert_element_type.default,
                args=(x, torch.float32),
            )

        # 替换 sum 的第 0 个输入
        new_args = list(node.args)
        new_args[0] = x_fp32
        node.args = tuple(new_args)

        # 强制 sum 在 fp32 上做累加（不管原来有没有 dtype 参数）
        node.kwargs = dict(node.kwargs) if node.kwargs else {}
        node.kwargs["dtype"] = torch.float32

        # ---------- 后 cast：sum(fp32) -> 原输出 dtype（若需要） ----------
        if orig_out_dtype != torch.float32:
            with g.inserting_after(node):
                y = g.call_function(
                    torch.ops.prims.convert_element_type.default,
                    args=(node, orig_out_dtype),
                )
            node.replace_all_uses_with(y)
            # 把 y.args[0] 改回 node（避免自引用）
            y.args = (node, orig_out_dtype)

    g.lint()
    gm.recompile()
    return gm

def insert_promote_cast_by_pos_prims(gm: GraphModule):
    g = gm.graph

    for node in list(g.nodes):
        if node.op != "call_function":
            continue
        if node.target not in PROMOTE_TYPE_OP:
            continue
        promote_pos = PROMOTE_TYPE_OP[node.target]
        out_val = node.meta.get("val", None)
        if not isinstance(out_val, torch.Tensor):
            continue
        target_dtype = out_val.dtype

        new_args = list(node.args)

        for idx in promote_pos:
            if idx >= len(new_args):
                continue
            arg = new_args[idx]
            if not isinstance(arg, Node):
                continue
            in_val = arg.meta.get("val", None)
            if not isinstance(in_val, torch.Tensor):
                continue
            if in_val.dtype == target_dtype:
                continue
            with g.inserting_before(node):
                cast = g.call_function(
                    torch.ops.prims.convert_element_type.default,
                    args=(arg, target_dtype),
                )
            new_args[idx] = cast
        node.args = tuple(new_args)

    g.lint()
    gm.recompile()
    return gm

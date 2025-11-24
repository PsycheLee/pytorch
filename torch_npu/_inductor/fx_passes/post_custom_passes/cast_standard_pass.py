import logging
import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef
from ...config import log
from .register_custom_pass import register_post_pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# @register_post_pass
# --- 定义哪些 op 是 dtype 无关的 ---
DTYPE_INSENSITIVE_OPS = {
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.select.int,
    torch.ops.aten.cat.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.gt.Scalar,
    torch.ops.aten.lt.Scalar,
    torch.ops.aten.logical_not.default,
}

CAST_OPS = {
    torch.ops.npu._npu_dtype_cast.default,
    torch.ops.aten.to.dtype,
    torch.ops.prims.convert_element_type.default,
}


@register_post_pass
def fold_cast(graph: torch.fx.Graph) -> None:
    logger.info(f"fold_cast: start scanning")
    changed = False
    to_delete = set()

    for node in list(graph.nodes):
        if not is_cast_node(node):
            continue

        src_cast = node
        if len(src_cast.args) == 0 or not isinstance(src_cast.args[0], torch.fx.Node):
            continue
        src_input = src_cast.args[0]
        src_input_dtype = normalize_dtype(get_node_dtype(src_input))
        cur_cast_dtype = normalize_dtype(get_dtype(src_cast))

        if src_input_dtype is None or cur_cast_dtype is None:
            continue
        if src_input_dtype == cur_cast_dtype:
            with graph.inserting_before(src_cast):
                src_cast.replace_all_uses_with(src_input)
            graph.erase_node(src_cast)
            changed = True

    if changed:
        graph.lint()  # 验证图有效性
        graph.eliminate_dead_code()  # 移除死代码
        log.info("fold_cast pass works")


# --- dtype 标准化 ---
def normalize_dtype(dt):
    if isinstance(dt, torch.dtype):
        return dt
    if isinstance(dt, str):
        try:
            return getattr(torch, dt)
        except:
            return None
    return None


# --- 判断 cast 节点 ---
def is_cast_node(node):
    return (
        node.op == "call_function"
        and node.target in CAST_OPS
    )


# --- 获取节点目标 dtype ---
def get_dtype(node):
    if node.target in CAST_OPS:
        return node.args[1] if len(node.args) > 1 else None
    return None


# --- 获取节点当前 dtype ---
def get_node_dtype(node):
    val = node.meta.get("val", None)
    if val is not None and hasattr(val, "dtype"):
        return val.dtype
    tmeta = node.meta.get("tensor_meta", None)
    if tmeta is not None and hasattr(tmeta, "dtype"):
        return tmeta.dtype
    return node.meta.get("dtype", None)
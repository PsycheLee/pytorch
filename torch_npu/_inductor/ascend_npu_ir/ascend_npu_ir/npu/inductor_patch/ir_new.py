"""
IR扩展补丁 - 使用扩展类替代monkey patch

这个文件提供了一种替代方案，通过使用扩展类而不是monkey patch
来支持traced_graph功能。

注意：这个文件目前保留用于向后兼容，建议迁移到ir_extensions模块。
"""

import torch
from torch._inductor import ir

# 标记是否使用扩展类模式
USE_EXTENDED_IR = True

def apply_ir_patches():
    """
    应用IR补丁
    
    如果USE_EXTENDED_IR为True，则不应用monkey patch，
    因为lowering.py会使用扩展类。
    
    如果USE_EXTENDED_IR为False，则应用传统的monkey patch。
    """
    if not USE_EXTENDED_IR:
        _apply_monkey_patches()

def _apply_monkey_patches():
    """应用传统的monkey patch（向后兼容）"""
    from .lowering import (
        fetch_graphs,
        merge_traced_graphs,
        node_id,
        clone,
        create_fake_input,
        subtract_graph
    )

    def _patch_loops_get_name(self):
        return self.node_name

    def _patch_loops_get_traced_graph(self):
        return self.traced_graph

    @classmethod
    def _patch_loops_create(cls, *args, **kwargs):
        origin_node = kwargs.pop("origin_node", None)
        traced_graph = kwargs.pop("traced_graph", None)
        node_name = kwargs.pop("node_name", None)
        tb = kwargs.pop("traceback", None)
        r = cls(*args, **kwargs)
        r._post_init_setattr("origin_node", origin_node)
        r._post_init_setattr("traceback", tb or r.traceback)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return ir.TensorBox.create(r)

    ir.Loops.get_name = _patch_loops_get_name
    ir.Loops.get_traced_graph = _patch_loops_get_traced_graph
    ir.Loops.create = _patch_loops_create

    # ... 其他monkey patch ...

# 默认不应用monkey patch，因为使用扩展类模式
if not USE_EXTENDED_IR:
    apply_ir_patches()

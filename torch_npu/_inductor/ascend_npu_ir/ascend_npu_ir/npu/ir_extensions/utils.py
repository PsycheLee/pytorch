from typing import Optional, List, Tuple, Union, Dict
import torch
from torch._inductor import ir

def try_get_buffer(inp):
    """递归查找Buffer"""
    if not hasattr(inp, 'data'):
        return False
    if isinstance(inp.data, ir.Buffer):
        return inp.data
    return try_get_buffer(inp.data)

def create_fake_input(size, stride, device, dtype):
    """创建假输入用于traced_graph"""
    from torch._inductor.virtualized import V
    from sympy import Expr, Integer

    size = [V.graph.sizevars.shape_env.create_symintnode(s, hint=None) \
            if isinstance(s, Expr) and not isinstance(s, Integer) else s for s in size]
    stride = [V.graph.sizevars.shape_env.create_symintnode(s, hint=None) \
              if isinstance(s, Expr) and not isinstance(s, Integer) else s for s in stride]
    with V.graph.fake_mode:
        fake_input = torch.empty_strided(size, stride, device=device, dtype=dtype)
    return fake_input

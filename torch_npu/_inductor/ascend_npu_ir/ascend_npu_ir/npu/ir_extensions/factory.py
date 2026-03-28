from typing import Optional, List, Any, Callable
import sympy
from sympy import Expr

import torch
from torch._inductor import ir, config
from torch._inductor.virtualized import ops, V

from .nodes import (
    ExtendedPointwise,
    ExtendedReduction,
    ExtendedExpandView,
    ExtendedPermuteView,
    ExtendedView,
    ExtendedSliceView,
    ExtendedDeviceCopy,
)

class IRExtendedFactory:
    """创建扩展IR节点的工厂类"""

    @staticmethod
    def create_pointwise(
        device,
        dtype,
        inner_fn,
        ranges,
        traced_graph=None,
        node_name=None
    ):
        """创建Pointwise节点"""
        r = ExtendedPointwise(
            device=device,
            dtype=dtype,
            inner_fn=inner_fn,
            ranges=ranges,
        )
        r._traced_graph = traced_graph
        r._node_name = node_name
        return r

    @staticmethod
    def create_reduction(
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: List[Expr],
        reduction_ranges: List[Expr],
        reduction_type: str,
        reduction_hint: ir.ReductionHint = ir.ReductionHint.DEFAULT,
        input_node: Optional[ir.IRNode] = None,
        traced_graph=None,
        node_name: str = None
    ):
        """创建Reduction节点"""
        return ExtendedReduction.create(
            device=device,
            dst_dtype=dst_dtype,
            src_dtype=src_dtype,
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type=reduction_type,
            reduction_hint=reduction_hint,
            input_node=input_node,
            traced_graph=traced_graph,
            node_name=node_name
        )

    @staticmethod
    def create_expand_view(x, new_size, traced_graph=None, node_name=None):
        """创建ExpandView节点"""
        return ExtendedExpandView.create(x, new_size, traced_graph=traced_graph, node_name=node_name)

    @staticmethod
    def create_permute_view(x, dims, traced_graph=None, node_name=None):
        """创建PermuteView节点"""
        return ExtendedPermuteView.create(x, dims, traced_graph=traced_graph, node_name=node_name)

    @staticmethod
    def create_view(x, new_size, traced_graph=None, node_name=None):
        """创建View节点"""
        return ExtendedView.create(x, new_size, traced_graph=traced_graph, node_name=node_name)

    @staticmethod
    def create_slice_view(x, dim, start, end, step=1, clamp=True, traced_graph=None, node_name=None):
        """创建SliceView节点"""
        return ExtendedSliceView.create(x, dim, start, end, step, clamp, traced_graph=traced_graph, node_name=node_name)

    @staticmethod
    def create_device_copy(x, device, non_blocking, traced_graph=None, node_name=None):
        """创建DeviceCopy节点"""
        return ExtendedDeviceCopy.create(x, device, non_blocking, traced_graph=traced_graph, node_name=node_name)

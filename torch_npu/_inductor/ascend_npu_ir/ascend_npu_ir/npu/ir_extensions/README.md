"""
IR扩展模块 - 用于替代inductor_patch/ir.py中的monkey patch

这个模块提供了扩展的IR类，支持traced_graph功能，
而不需要通过monkey patch修改Torch内部类。

使用方式：
    from ascend_npu_ir.npu.ir_extensions import (
        ExtendedPointwise as Pointwise,
        ExtendedReduction as Reduction,
        ExtendedBaseView as BaseView,
        # ... 其他扩展类
    )
"""

# 导入所有扩展类
from .base import TracedGraphMixin
from .nodes import (
    ExtendedLoops,
    ExtendedPointwise,
    ExtendedReduction,
    ExtendedBaseView,
    ExtendedExpandView,
    ExtendedPermuteView,
    ExtendedView,
    ExtendedSliceView,
    ExtendedBuffer,
    ExtendedConcatKernel,
    ExtendedExternKernel,
    ExtendedDeviceCopy,
    ExtendedMultiOutput,
    ExtendedMutableBox,
)
from .factory import IRExtendedFactory
from .utils import try_get_buffer, create_fake_input

__all__ = [
    'TracedGraphMixin',
    'ExtendedLoops',
    'ExtendedPointwise',
    'ExtendedReduction',
    'ExtendedBaseView',
    'ExtendedExpandView',
    'ExtendedPermuteView',
    'ExtendedView',
    'ExtendedSliceView',
    'ExtendedBuffer',
    'ExtendedConcatKernel',
    'ExtendedExternKernel',
    'ExtendedDeviceCopy',
    'ExtendedMultiOutput',
    'ExtendedMutableBox',
    'IRExtendedFactory',
    'try_get_buffer',
    'create_fake_input',
]

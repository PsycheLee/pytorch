import triton
import triton.language as tl

try:
    import triton.language.extra.cann.libdevice as libdevice
except ImportError:
    import triton.language.extra.ascend.libdevice as libdevice
from torch._inductor.runtime import triton_helpers

try:
    extension = tl.extra.cann.extension
except AttributeError:
    extension = tl.extra.ascend.extension
math = tl.math


@triton.jit
def maximum(a, b):
    return tl.maximum(a, b, tl.PropagateNan.ALL)


@triton.jit
def minimum(a, b):
    return tl.minimum(a, b, tl.PropagateNan.ALL)


triton_helpers.maximum = maximum
triton_helpers.minimum = minimum

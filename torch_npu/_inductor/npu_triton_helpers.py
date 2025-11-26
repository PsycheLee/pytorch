import triton
import triton.language as tl

import triton.language.extra.ascend.libdevice as libdevice
from torch._inductor.runtime import triton_helpers

libdevice = tl.extra.ascend.libdevice
math = tl.math


@triton.jit
def maximum(a, b):
    return tl.maximum(a, b, tl.PropagateNan.ALL)


@triton.jit
def minimum(a, b):
    return tl.minimum(a, b, tl.PropagateNan.ALL)


triton_helpers.maximum = maximum
triton_helpers.minimum = minimum


@triton.jit
def index_select(source, index, index_bound, index_size, tile_offset, tile_size, src_shape, ): 
    base_x1 = tl.arange(0, tile_size)
    tmp1 = tl.full([index_size], index_bound, tl.int32)
    tmp2 = index + tmp1
    tmp3 = index < 0
    tmp4 = tl.where(tmp3, tmp2, index)
    tmp6 = tl.zeros((index_size, tile_size), source.dtype.element_ty)
    for i in range(0, index_size):
        gather_offset = tl.get_element(tmp4, (i,)) * tile_size 
        val = tl.load(source + gather_offset + tile_offset + base_x1)
        tmp6 = tl.insert_slice(tmp6, val[None, :], offsets=(i, 0), sizes=(1, tile_size), strides=(1, 1))
    return tmp6

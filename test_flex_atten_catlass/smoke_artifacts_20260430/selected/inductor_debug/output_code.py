# AOT ID: ['1_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.codegen.multi_kernel import MultiKernelCall
import torch_npu
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch_npu._C import _npu_getCurrentRawStream as get_raw_stream
import torch_npu._inductor.npu_triton_heuristics as triton_heuristics
from torch_npu._C import _npu_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /tmp/flexatten_inductor_cache_smoke_manual_20260429/k6/ck6ek75wmiqkldgeokyfz3rxogctx33umptrlm5rb3ppzsbldhof.py
# Topologically Sorted Source Nodes: [dense_mask], Original ATen: [aten.new_zeros]
# Source node to ATen node mapping:
#   dense_mask => full_default_1
# Graph fragment:
#   %full_default_1 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 1, 1, 2], 0), kwargs = {dtype: torch.int32, layout: torch.strided, device: npu:0, pin_memory: False})
# SchedulerNodes: [SchedulerNode(name='op0')]

triton_poi_fused_new_zeros_0 = async_compile.triton('triton_poi_fused_new_zeros_0', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
from torch_npu._inductor import npu_triton_heuristics as triton_heuristics
from torch_npu._inductor.npu_triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints=[2], 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i32', 'x0_numel': 'i64'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=40, cc='Ascend910B3', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_new_zeros_0', 'mutated_arg_names': [], 'backend_hash': '011ADC744EC7327E0966FE326F3190EF00BA89928C4FAA3BC3769D863889216F', 'split_axis': [0], 'tiling_axis': [0], 'no_loop_axis': [], 'axis_names': ['x0'], 'low_dims': {0}, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.int32, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_new_zeros_0(out_ptr0, x0_numel, X0BLOCK : tl.constexpr, X0BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        tmp0 = tl.full([1], 0, tl.int32)
        tl.store(out_ptr0 + (x0), tmp0, x0_mask)
''', device_str='npu')


# kernel path: /tmp/flexatten_inductor_cache_smoke_manual_20260429/rn/crngr2dyjbfrbzafkzk3koh4gejxqpu3szobmrrx7ba3napvytub.py
# Topologically Sorted Source Nodes: [setitem], Original ATen: [aten.arange]
# Source node to ATen node mapping:
#   setitem => iota_3
# Graph fragment:
#   %iota_3 : [num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (1,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: npu:0, requires_grad: False})
# SchedulerNodes: [SchedulerNode(name='op1')]

triton_poi_fused_arange_1 = async_compile.triton('triton_poi_fused_arange_1', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
from torch_npu._inductor import npu_triton_heuristics as triton_heuristics
from torch_npu._inductor.npu_triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints=[1, 1], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i64'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=40, cc='Ascend910B3', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_arange_1', 'mutated_arg_names': [], 'backend_hash': '011ADC744EC7327E0966FE326F3190EF00BA89928C4FAA3BC3769D863889216F', 'split_axis': [], 'tiling_axis': [], 'no_loop_axis': [], 'axis_names': [], 'low_dims': set(), 'numof_reduction_axis': 0, 'split_axis_dtype': None, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_1(out_ptr0):
    tmp0 = tl.full([], 0, tl.int64)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp0, None)
''', device_str='npu')


# kernel path: /tmp/flexatten_inductor_cache_smoke_manual_20260429/nd/cndvb4qg2l3ze5y5nn6zsfndceytyjrauw45njyjbqrzixc354xs.py
# Topologically Sorted Source Nodes: [arange], Original ATen: [aten.arange]
# Source node to ATen node mapping:
#   arange => iota
# Graph fragment:
#   %iota : [num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (1,), kwargs = {start: 0, step: 1, dtype: torch.int32, device: npu:0, requires_grad: False})
# SchedulerNodes: [SchedulerNode(name='op3')]

triton_poi_fused_arange_2 = async_compile.triton('triton_poi_fused_arange_2', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
from torch_npu._inductor import npu_triton_heuristics as triton_heuristics
from torch_npu._inductor.npu_triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints=[1, 1], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=40, cc='Ascend910B3', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_arange_2', 'mutated_arg_names': [], 'backend_hash': '011ADC744EC7327E0966FE326F3190EF00BA89928C4FAA3BC3769D863889216F', 'split_axis': [], 'tiling_axis': [], 'no_loop_axis': [], 'axis_names': [], 'low_dims': set(), 'numof_reduction_axis': 0, 'split_axis_dtype': None, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_2(out_ptr0):
    tmp0 = tl.full([], 0, tl.int32)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp0, None)
''', device_str='npu')


# kernel path: /tmp/flexatten_inductor_cache_smoke_manual_20260429/cd/ccd3y2o4v5d5lv72ohryt6niamshvtxeowl4k5gg3r2uos4l73sf.py
# Topologically Sorted Source Nodes: [col_range, index_mask, child_1, valid_indices], Original ATen: [aten.arange, aten.lt, aten.zeros, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   child_1 => full_default
#   col_range => iota_1
#   index_mask => lt
#   valid_indices => full_default_2, where
# Graph fragment:
#   %iota_1 : [num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (1,), kwargs = {start: 0, step: 1, dtype: torch.int32, device: npu:0, requires_grad: False})
#   %lt : [num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%iota_1, %unsqueeze_1), kwargs = {})
#   %full_default : [num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 1, 1, 1], 0), kwargs = {dtype: torch.int32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %full_default_2 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1), kwargs = {dtype: torch.int32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %full_default, %full_default_2), kwargs = {})
# SchedulerNodes: [SchedulerNode(name='op4')]

triton_poi_fused_arange_lt_scalar_tensor_where_3 = async_compile.triton('triton_poi_fused_arange_lt_scalar_tensor_where_3', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
from torch_npu._inductor import npu_triton_heuristics as triton_heuristics
from torch_npu._inductor.npu_triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints=[1, 1], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=40, cc='Ascend910B3', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_arange_lt_scalar_tensor_where_3', 'mutated_arg_names': [], 'backend_hash': '011ADC744EC7327E0966FE326F3190EF00BA89928C4FAA3BC3769D863889216F', 'split_axis': [], 'tiling_axis': [], 'no_loop_axis': [], 'axis_names': [], 'low_dims': set(), 'numof_reduction_axis': 0, 'split_axis_dtype': None, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_lt_scalar_tensor_where_3(out_ptr0):
    tmp0 = tl.full([], 0, tl.int32)
    tmp1 = tl.full([], 1, tl.int32)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.where(tmp2, tmp0, tmp1)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp3, None)
''', device_str='npu')


# kernel path: /tmp/flexatten_inductor_cache_smoke_manual_20260429/pd/cpdl7s5yde4y524f2tdf4e3sap2u5cxzodtglt5opyqn3y7qq2eg.py
# Topologically Sorted Source Nodes: [setitem], Original ATen: [aten.view]
# Source node to ATen node mapping:
#   setitem => full_default_3
# Graph fragment:
#   %full_default_3 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 1, 1, 1], 1), kwargs = {dtype: torch.int32, layout: torch.strided, device: npu:0, pin_memory: False})
# SchedulerNodes: [SchedulerNode(name='op5')]

triton_poi_fused_view_4 = async_compile.triton('triton_poi_fused_view_4', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
from torch_npu._inductor import npu_triton_heuristics as triton_heuristics
from torch_npu._inductor.npu_triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints=[1, 1], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=40, cc='Ascend910B3', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_view_4', 'mutated_arg_names': [], 'backend_hash': '011ADC744EC7327E0966FE326F3190EF00BA89928C4FAA3BC3769D863889216F', 'split_axis': [], 'tiling_axis': [], 'no_loop_axis': [], 'axis_names': [], 'low_dims': set(), 'numof_reduction_axis': 0, 'split_axis_dtype': None, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_view_4(out_ptr0):
    tmp0 = tl.full([], 1, tl.int32)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp0, None)
''', device_str='npu')


# kernel path: /tmp/flexatten_inductor_cache_smoke_manual_20260429/7o/c7ohb7yzxccbmyikzh45zc34vjwxg3t4po6h3efra6sus6am2m4c.py
# Topologically Sorted Source Nodes: [flex_attention], Original ATen: []
# Source node to ATen node mapping:
#   flex_attention => flex_attention
# Graph fragment:
#   %flex_attention : [num_users=1] = call_function[target=torch.ops.higher_order.flex_attention](args = (%arg0_1, %arg1_1, %arg2_1, %sdpa_score0, (1, 1, %full, %full_default, None, None, %convert_element_type, %convert_element_type_1, None, None, 1073741824, 1073741824, %sdpa_mask0), 0.08838834764831843, {BACKEND: CATLASS_FAI, PRESCALE_QK: False, ROWS_GUARANTEED_SAFE: False, BLOCKS_ARE_CONTIGUOUS: False, WRITE_DQ: True, OUTPUT_LOGSUMEXP: True}, (), ()), kwargs = {})
catlass_fused_5 = async_compile.catlass(r'''
#include <exception>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include <acl/acl.h>
#include <runtime/rt_ffts.h>
#include <tiling/platform/platform_ascendc.h>

#include <cstddef>
#include <cstdint>

#include "catlass/catlass.hpp"
#include "tla/tensor.hpp"


// We compile all models with -fvisibility=hidden. Any symbols that need to be
// exposed in the final shared library must be declared with PT_EXPORT to make
// them visible.
#ifdef __GNUC__ // Applies to any compiler with GNU extensions (clang and g++)
#define PT_EXPORT __attribute__((__visibility__("default")))
#else
#ifdef _WIN32
#define PT_EXPORT __declspec(dllexport)
#else
#define PT_EXPORT
#endif
#endif

#define ACL_CHECK(status)                                                                    \
    do {                                                                                     \
        aclError error = status;                                                             \
        if (error != ACL_ERROR_NONE) {                                                       \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << error << std::endl;  \
        }                                                                                    \
    } while (0)

// Macro function for unwinding rt errors.
#define RT_CHECK(status)                                                                     \
    do {                                                                                     \
        rtError_t error = status;                                                            \
        if (error != RT_ERROR_NONE) {                                                        \
            std::cerr << __FILE__ << ":" << __LINE__ << " rtError:" << error << std::endl;   \
        }                                                                                    \
    } while (0)

using namespace Catlass;
using namespace tla;

// Macro function for unwinding catlass errors.
#define CATLASS_CHECK(status)                                                                \
    do {                                                                                     \
        Catlass::Status error = status;                                                      \
        if (error != Catlass::Status::kSuccess) {                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << " raise catlassError" << std::endl;  \
        }                                                                                    \
    } while (0)


#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "fai_kernel.cpp"
#include "fai_tiling.cpp"

namespace {
constexpr size_t kFaiAlignBytes = 64;

size_t AlignUpHost(size_t value, size_t align) {
    return (value + align - 1) / align * align;
}

size_t ReserveWorkspace(size_t &offset, size_t bytes) {
    offset = AlignUpHost(offset, kFaiAlignBytes);
    size_t current = offset;
    offset += bytes;
    return current;
}

uint8_t* MaybePackBhsdToShd(
    uint8_t* packed,
    uint8_t* src,
    int32_t numHeads,
    int32_t seqLen,
    int32_t headDim,
    int64_t strideH,
    int64_t strideS) {
    if (strideH == headDim && strideS == numHeads * headDim) {
        return src;
    }
    size_t rowBytes = static_cast<size_t>(headDim) * sizeof(half);
    for (int32_t s = 0; s < seqLen; ++s) {
        for (int32_t h = 0; h < numHeads; ++h) {
            size_t srcOffset = static_cast<size_t>(h * strideH + s * strideS) * sizeof(half);
            size_t dstOffset = static_cast<size_t>(s * numHeads * headDim + h * headDim) * sizeof(half);
            ACL_CHECK(aclrtMemcpy(
                packed + dstOffset,
                rowBytes,
                src + srcOffset,
                rowBytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE));
        }
    }
    return packed;
}

size_t GetFaiMvpWorkspaceSize(uint32_t block_dim, int32_t numHeads, int32_t kvHeads) {
    size_t offset = 0;
    ReserveWorkspace(offset, sizeof(int64_t));   // q seq len
    ReserveWorkspace(offset, sizeof(int64_t));   // kv seq len
    ReserveWorkspace(offset, sizeof(int32_t));   // block table
    ReserveWorkspace(offset, sizeof(FATilingData));

    ReserveWorkspace(offset, static_cast<size_t>(numHeads) * 128 * 128 * sizeof(half));
    ReserveWorkspace(offset, static_cast<size_t>(kvHeads) * 128 * 128 * sizeof(half));
    ReserveWorkspace(offset, static_cast<size_t>(kvHeads) * 128 * 128 * sizeof(half));

    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3);
    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(half) * FAInferTiling::NUM3);
    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3);
    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3);
    return AlignUpHost(offset, kFaiAlignBytes);
}
} // namespace

extern "C" {
PT_EXPORT int catlass_fused_5(const half* X, const half* W, const half* Bias, half* Y, const int M, const int N, const int K, size_t* workspace_size, uint8_t* workspace, aclrtStream stream) {
    try {
        auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        uint32_t blockDim = static_cast<uint32_t>(aicCoreNum);

        constexpr int32_t batch = 1;
        constexpr int32_t qSeqlen = 128;
        constexpr int32_t kvSeqlen = 128;
        constexpr int32_t embeddingSize = 128;
        constexpr int32_t blockSize = 128;
        constexpr int32_t maskType = 0;
        int32_t numHeads = 8;
        int32_t kvHeads = 8;
        int32_t numBlocks = 1;

        if (workspace_size) {
            *workspace_size = GetFaiMvpWorkspaceSize(blockDim, numHeads, kvHeads);
            return 0;
        }
        if (workspace == nullptr) {
            std::cerr << "CATLASS FAI MVP requires a non-null workspace." << std::endl;
            return -1;
        }

        uint8_t* deviceQ = (uint8_t*)(X);
        uint8_t* deviceK = (uint8_t*)(W);
        uint8_t* deviceV = (uint8_t*)(Bias);
        uint8_t* deviceO = (uint8_t*)(Y);

        size_t offset = 0;
        uint8_t* qSeqDevice = workspace + ReserveWorkspace(offset, sizeof(int64_t));
        uint8_t* kvSeqDevice = workspace + ReserveWorkspace(offset, sizeof(int64_t));
        uint8_t* blockTableDevice = workspace + ReserveWorkspace(offset, sizeof(int32_t));
        uint8_t* tilingDevice = workspace + ReserveWorkspace(offset, sizeof(FATilingData));

        uint64_t qPackedSize = static_cast<uint64_t>(numHeads) * qSeqlen * embeddingSize * sizeof(half);
        uint64_t kPackedSize = static_cast<uint64_t>(kvHeads) * kvSeqlen * embeddingSize * sizeof(half);
        uint64_t vPackedSize = static_cast<uint64_t>(kvHeads) * kvSeqlen * embeddingSize * sizeof(half);
        uint8_t* qPackedDevice = workspace + ReserveWorkspace(offset, qPackedSize);
        uint8_t* kPackedDevice = workspace + ReserveWorkspace(offset, kPackedSize);
        uint8_t* vPackedDevice = workspace + ReserveWorkspace(offset, vPackedSize);

        uint64_t mm1OutSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
        uint64_t smOnlineOutSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(half) * FAInferTiling::NUM3;
        uint64_t mm2OutSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
        uint64_t updateSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;

        uint8_t* sDevice = workspace + ReserveWorkspace(offset, mm1OutSize);
        uint8_t* pDevice = workspace + ReserveWorkspace(offset, smOnlineOutSize);
        uint8_t* oTempDevice = workspace + ReserveWorkspace(offset, mm2OutSize);
        uint8_t* oUpdateDevice = workspace + ReserveWorkspace(offset, updateSize);

        int64_t qSeqHost[batch] = {qSeqlen};
        int64_t kvSeqHost[batch] = {kvSeqlen};
        int32_t blockTableHost[1] = {0};

        FAInferTiling::FAInfo faInfo;
        faInfo.numTokens = qSeqlen;
        faInfo.numHeads = numHeads;
        faInfo.embeddingSize = embeddingSize;
        faInfo.numBlocks = numBlocks;
        faInfo.blockSize = blockSize;
        faInfo.kvHeads = kvHeads;
        faInfo.batch = batch;
        faInfo.maskType = static_cast<FAInferTiling::MaskType>(maskType);
        faInfo.qSeqlenList = qSeqHost;
        faInfo.kvSeqlenList = kvSeqHost;

        FATilingData faTilingData;
        if (FAInferTiling::GetFATilingParam(faInfo, blockDim, faTilingData) != 0) {
            std::cerr << "CATLASS FAI MVP tiling failed." << std::endl;
            return -1;
        }

        ACL_CHECK(aclrtMemcpy(qSeqDevice, sizeof(qSeqHost), qSeqHost, sizeof(qSeqHost), ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(kvSeqDevice, sizeof(kvSeqHost), kvSeqHost, sizeof(kvSeqHost), ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(blockTableDevice, sizeof(blockTableHost), blockTableHost, sizeof(blockTableHost), ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(tilingDevice, sizeof(FATilingData), &faTilingData, sizeof(FATilingData), ACL_MEMCPY_HOST_TO_DEVICE));

        uint8_t* faiQ = MaybePackBhsdToShd(
            qPackedDevice, deviceQ, numHeads, qSeqlen, embeddingSize, 16384, 128);
        uint8_t* faiK = MaybePackBhsdToShd(
            kPackedDevice, deviceK, kvHeads, kvSeqlen, embeddingSize, 16384, 128);
        uint8_t* faiV = MaybePackBhsdToShd(
            vPackedDevice, deviceV, kvHeads, kvSeqlen, embeddingSize, 16384, 128);

        uint64_t fftsAddr{0};
        uint32_t fftsLen{0};
        RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

        FAInferFp16<<<blockDim, nullptr, stream>>>(
            fftsAddr,
            faiQ,
            faiK,
            faiV,
            nullptr,
            blockTableDevice,
            deviceO,
            qSeqDevice,
            kvSeqDevice,
            sDevice,
            pDevice,
            oTempDevice,
            oUpdateDevice,
            tilingDevice
        );
    }
    catch (std::exception& e) {
        std::cerr << "Runtime error: " << e.what() << std::endl;
        return -1;
    }
    catch (...) {
        return -1;
    }
    return 0;
}
}
''', 'so', aot_compile=False, is_mix=True)


# kernel path: /tmp/flexatten_inductor_cache_smoke_manual_20260429/to/ctor3qtliv6uf2of3ivjkmgrr6awcvcimjcq547jcy4wekfcddw5.py
# Topologically Sorted Source Nodes: [flex_attention], Original ATen: []
# Source node to ATen node mapping:
#   flex_attention => getitem_2
# Graph fragment:
#   %getitem_2 : [num_users=1] = call_function[target=operator.getitem](args = (%flex_attention, 0), kwargs = {})
# SchedulerNodes: [SchedulerNode(name='op13')]

triton_poi_fused_6 = async_compile.triton('triton_poi_fused_6', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
from torch_npu._inductor import npu_triton_heuristics as triton_heuristics
from torch_npu._inductor.npu_triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints=[8, 128, 128], 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'out_ptr0': '*fp16', 'z0_numel': 'i64', 'y1_numel': 'i64', 'x2_numel': 'i64'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=40, cc='Ascend910B3', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_6', 'mutated_arg_names': [], 'backend_hash': '011ADC744EC7327E0966FE326F3190EF00BA89928C4FAA3BC3769D863889216F', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'low_dims': {2}, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_6(in_ptr0, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK : tl.constexpr, Y1BLOCK : tl.constexpr, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    x2_numel = 128
    X2BLOCK_SUB: tl.constexpr = 128
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        z0_0 = z0_offset + (loop_z0 * Z0BLOCK_SUB) + base_z0[:,None,None]
        z0 = z0_offset + (loop_z0 * Z0BLOCK_SUB) + base_z0[None,:,None]
        z0_mask = z0 < min(Z0BLOCK+z0_offset, z0_numel)
        z0_0_mask = z0_0 < min(Z0BLOCK+z0_offset, z0_numel)
        for loop_y1 in range(loops_y1):
            y1_1 = y1_offset + (loop_y1 * Y1BLOCK_SUB) + base_y1[None,:,None]
            y1 = y1_offset + (loop_y1 * Y1BLOCK_SUB) + base_y1[:,None,None]
            y1_mask = y1 < min(Y1BLOCK+y1_offset, y1_numel)
            y1_1_mask = y1_1 < min(Y1BLOCK+y1_offset, y1_numel)
            x2 = base_x2[None,None,:]
            tmp0 = tl.load(in_ptr0 + (x2 + 128*z0 + 1024*y1), z0_mask & y1_mask)
            tl.store(out_ptr0 + (x2 + 128*y1_1 + 16384*z0_0), tmp0.permute([1, 0, 2]), y1_1_mask & z0_0_mask)
''', device_str='npu')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1 = args
    args.clear()
    with torch.npu.utils.device(0):
        torch.npu.set_device(0)
        buf0 = empty_strided((1, 1, 1, 2), (2, 2, 2, 1), device='npu', dtype=torch.int32)
        # Topologically Sorted Source Nodes: [dense_mask], Original ATen: [aten.new_zeros]
        stream0 = get_raw_stream(0)
        triton_poi_fused_new_zeros_0.run(buf0, 2, stream=stream0)
        buf1 = empty_strided((1, ), (1, ), device='npu', dtype=torch.int64)
        # Topologically Sorted Source Nodes: [setitem], Original ATen: [aten.arange]
        stream0 = get_raw_stream(0)
        triton_poi_fused_arange_1.run(buf1, stream=stream0)
        buf2 = empty_strided((1, ), (1, ), device='npu', dtype=torch.int64)
        # Topologically Sorted Source Nodes: [setitem], Original ATen: [aten.arange]
        stream0 = get_raw_stream(0)
        triton_poi_fused_arange_1.run(buf2, stream=stream0)
        buf3 = empty_strided((1, ), (1, ), device='npu', dtype=torch.int32)
        # Topologically Sorted Source Nodes: [arange], Original ATen: [aten.arange]
        stream0 = get_raw_stream(0)
        triton_poi_fused_arange_2.run(buf3, stream=stream0)
        buf4 = empty_strided((1, 1, 1, 1), (1, 1, 1, 1), device='npu', dtype=torch.int32)
        # Topologically Sorted Source Nodes: [col_range, index_mask, child_1, valid_indices], Original ATen: [aten.arange, aten.lt, aten.zeros, aten.scalar_tensor, aten.where]
        stream0 = get_raw_stream(0)
        triton_poi_fused_arange_lt_scalar_tensor_where_3.run(buf4, stream=stream0)
        buf5 = empty_strided((1, 1, 1, 1), (1, 1, 1, 1), device='npu', dtype=torch.int32)
        # Topologically Sorted Source Nodes: [setitem], Original ATen: [aten.view]
        stream0 = get_raw_stream(0)
        triton_poi_fused_view_4.run(buf5, stream=stream0)
        # Topologically Sorted Source Nodes: [dense_mask, setitem], Original ATen: [aten.new_zeros, aten.view, aten.index_put]
        buf6 = torch.ops.aten.index_put_.default(buf0, [reinterpret_tensor(buf1, (1, 1, 1, 1), (0, 0, 0, 0), 0), reinterpret_tensor(buf2, (1, 1, 1), (0, 0, 0), 0), reinterpret_tensor(buf3, (1, 1), (0, 0), 0), buf4], buf5)
        del buf0
        del buf1
        del buf2
        del buf3
        del buf4
        del buf5
        buf11 = empty_strided((1, 8, 128, 128), (131072, 128, 1024, 1), device='npu', dtype=torch.float16)
        workspace_0 = empty_strided((110887232, ), (1, ), device='npu', dtype=torch.uint8)
        stream0 = get_raw_stream(0)
        catlass_fused_5.catlass_fused_5(c_void_p(arg0_1.data_ptr()), c_void_p(arg1_1.data_ptr()), c_void_p(arg2_1.data_ptr()), c_void_p(buf11.data_ptr()), 128, 128, 128, None, c_void_p(workspace_0.data_ptr()), c_void_p(stream0))
        del workspace_0
        del arg0_1
        del arg1_1
        del arg2_1
        buf13 = empty_strided((1, 8, 128, 128), (131072, 16384, 128, 1), device='npu', dtype=torch.float16)
        # Topologically Sorted Source Nodes: [flex_attention], Original ATen: []
        stream0 = get_raw_stream(0)
        triton_poi_fused_6.run(buf11, buf13, 8, 128, 128, stream=stream0)
        del buf11
    return (buf13, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((1, 8, 128, 128), (131072, 16384, 128, 1), device='npu:0', dtype=torch.float16)
    arg1_1 = rand_strided((1, 8, 128, 128), (131072, 16384, 128, 1), device='npu:0', dtype=torch.float16)
    arg2_1 = rand_strided((1, 8, 128, 128), (131072, 16384, 128, 1), device='npu:0', dtype=torch.float16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)

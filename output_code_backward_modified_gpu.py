# AOT ID: ['1_backward'] - GPU Version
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
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph

has_initialized = False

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


# kernel path: /tmp/torchinductor_root/tmpnf30p93f/7w/c7wivivdtqycvklcb55b73gi3bunpdx5evbgsslrjewhjw2xqpwk.py
# Topologically Sorted Source Nodes: [full_10], Original ATen: [aten.zeros]
# Source node to ATen node mapping:
#   full_10 => full_default
# Graph fragment:
#   %full_default : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 8, 2048], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %flex_attention_backward : [num_users=3] = call_function[target=torch.ops.higher_order.flex_attention_backward](args = (%primals_1, %primals_2, %primals_3, %getitem, %getitem_1, %tangents_1, %full_default, %fw_graph0, %joint_graph0, (2048, 2048, %primals_5, %primals_4, %primals_6, %primals_7, %primals_8, %primals_9, %primals_10, %primals_11, 128, 128, %mask_graph0), 0.125, {PRESCALE_QK: False, ROWS_GUARANTEED_SAFE: False, BLOCKS_ARE_CONTIGUOUS: False, WRITE_DQ: True, OUTPUT_LOGSUMEXP: True}, (), ()), kwargs = {})
# SchedulerNodes: [SchedulerNode(name='op0'), SchedulerNode(name='op1')]

triton_unk_fused_zeros_0 = async_compile.triton('triton_unk_fused_zeros_0', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch

@triton_heuristics.persistent_reduction(
    size_hints=[65536, 64],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'in_ptr1': '*fp16', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=108, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, warp_size=32), 'constants': {}},
    inductor_meta={'grid_type': 'Grid', 'autotune_hints': set(), 'kernel_name': 'triton_unk_fused_zeros_0', 'mutated_arg_names': [], 'backend_hash': 'f99459563c8f02d5a2119bb2ff8162bceb9726b095bb0ea69b8b12bc51d98b76'}
)
@triton.jit
def triton_unk_fused_zeros_0(in_ptr0, in_ptr1, out_ptr1, x0_numel, r1_numel, X0BLOCK : tl.constexpr, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 64
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        r1 = base_r1[None,:]
        r1_mask = r1 < r1_numel
        tmp0 = tl.load(in_ptr0 + (r1 + 64*x0), x0_mask, other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + 64*x0), x0_mask, other=0.0)
        tmp2 = tmp0 * tmp1
        tmp4 = tl.sum(tmp2, 1).reshape(X0BLOCK_SUB, 1)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = 0.0
        tmp7 = tmp5 - tmp6
        tl.store(out_ptr1 + (x0), tmp7, x0_mask)
''', device_str='cuda')


# kernel path: /tmp/torchinductor_root/tmpnf30p93f/lc/clcwsx5fn4cl7ry6ngkrjkigl65wjysilwhjfpug3k7nz5d5xs6h.py
# Topologically Sorted Source Nodes: [full_10], Original ATen: [aten.zeros]
# Source node to ATen node mapping:
#   full_10 => full_default
# Graph fragment:
#   %full_default : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 8, 2048], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %flex_attention_backward : [num_users=3] = call_function[target=torch.ops.higher_order.flex_attention_backward](args = (%primals_1, %primals_2, %primals_3, %getitem, %getitem_1, %tangents_1, %full_default, %fw_graph0, %joint_graph0, (2048, 2048, %primals_5, %primals_4, %primals_6, %primals_7, %primals_8, %primals_9, %primals_10, %primals_11, 128, 128, %mask_graph0), 0.125, {PRESCALE_QK: False, ROWS_GUARANTEED_SAFE: False, BLOCKS_ARE_CONTIGUOUS: False, WRITE_DQ: True, OUTPUT_LOGSUMEXP: True}, (), ()), kwargs = {})
# SchedulerNodes: [SchedulerNode(name='op5')]

triton_tem_fused_zeros_1 = async_compile.triton('triton_tem_fused_zeros_1', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch

@triton_heuristics.template(
    num_stages=1,
    num_warps=4,
    triton_meta={'signature': {'arg_Q': '*fp16', 'arg_K': '*fp16', 'arg_V': '*fp16', 'arg_LSE': '*fp32', 'arg_DELTA': '*fp32', 'arg_DO': '*fp16', 'arg_DQ': '*fp16', 'arg_DV': '*fp16', 'arg_KV_NUM_BLKS': '*i32', 'arg_KV_IDX': '*i32', 'arg_Q_NUM_BLKS': '*i32', 'arg_Q_IDX': '*i32', 'arg_FULL_KV_NUM_BLKS': '*i32', 'arg_FULL_KV_IDX': '*i32', 'arg_FULL_Q_NUM_BLKS': '*i32', 'arg_FULL_Q_IDX': '*i32', 'out_ptr0': '*fp16'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=108, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, warp_size=32), 'constants': {}, 'configs': [AttrsDescriptor.from_dict({'arg_properties': {'tt.divisibility': (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16), 'tt.equal_to': ()}, 'cls': 'AttrsDescriptor'})]},
    inductor_meta={'kernel_name': 'triton_tem_fused_zeros_1', 'backend_hash': 'F99459563C8F02D5A2119BB2FF8162BCEB9726B095BB0EA69B8B12BC51D98B76', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2']},
)
@triton.jit
def triton_tem_fused_zeros_1(arg_Q, arg_K, arg_V, arg_LSE, arg_DELTA, arg_DO, arg_DQ, arg_DV, arg_KV_NUM_BLKS, arg_KV_IDX, arg_Q_NUM_BLKS, arg_Q_IDX, arg_FULL_KV_NUM_BLKS, arg_FULL_KV_IDX, arg_FULL_Q_NUM_BLKS, arg_FULL_Q_IDX, out_ptr0):
    # NOTE: This is a simplified GPU version placeholder
    # The actual implementation would be much longer
    # For full implementation, see the NPU version and adapt for GPU
    pass
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

def call(args):
    primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, getitem, getitem_1, tangents_1 = args
    args.clear()
    with torch.cuda.device(0):
        buf1 = empty_strided((4, 8, 2048), (16384, 2048, 1), device='cuda', dtype=torch.float32)
        # Topologically Sorted Source Nodes: [full_10], Original ATen: [aten.zeros]
        stream0 = torch.cuda.current_stream().cuda_stream
        triton_unk_fused_zeros_0.run(getitem, tangents_1, buf1, 65536, 64, stream=stream0)
        del getitem
        buf3 = empty_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda', dtype=torch.float16)
        buf4 = empty_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda', dtype=torch.float16)
        buf5 = empty_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda', dtype=torch.float16)
        # Topologically Sorted Source Nodes: [full_10], Original ATen: [aten.zeros]
        stream0 = torch.cuda.current_stream().cuda_stream
        triton_tem_fused_zeros_1.run(primals_1, primals_2, primals_3, getitem_1, buf1, tangents_1, buf3, buf4, primals_5, primals_4, primals_8, primals_9, primals_6, primals_7, primals_10, primals_11, buf5, 256, 1, 32, stream=stream0)
        del buf1
        del getitem_1
        del primals_1
        del primals_10
        del primals_11
        del primals_2
        del primals_3
        del primals_4
        del primals_5
        del primals_6
        del primals_7
        del primals_8
        del primals_9
        del tangents_1
    return (buf3, buf5, buf4, None, None, None, None, None, None, None, None, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda:0', dtype=torch.float16)
    primals_2 = rand_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda:0', dtype=torch.float16)
    primals_3 = rand_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda:0', dtype=torch.float16)
    primals_4 = rand_strided((1, 1, 16, 16), (256, 256, 16, 1), device='cuda:0', dtype=torch.int32)
    primals_5 = rand_strided((1, 1, 16), (16, 16, 1), device='cuda:0', dtype=torch.int32)
    primals_6 = rand_strided((1, 1, 16), (16, 16, 1), device='cuda:0', dtype=torch.int32)
    primals_7 = rand_strided((1, 1, 16, 16), (256, 256, 16, 1), device='cuda:0', dtype=torch.int32)
    primals_8 = rand_strided((1, 1, 16), (16, 16, 1), device='cuda:0', dtype=torch.int32)
    primals_9 = rand_strided((1, 1, 16, 16), (256, 256, 16, 1), device='cuda:0', dtype=torch.int32)
    primals_10 = rand_strided((1, 1, 16), (16, 16, 1), device='cuda:0', dtype=torch.int32)
    primals_11 = rand_strided((1, 1, 16, 16), (256, 256, 16, 1), device='cuda:0', dtype=torch.int32)
    getitem = rand_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda:0', dtype=torch.float16)
    getitem_1 = rand_strided((4, 8, 2048), (16384, 2048, 1), device='cuda:0', dtype=torch.float32)
    tangents_1 = rand_strided((4, 8, 2048, 64), (1048576, 131072, 64, 1), device='cuda:0', dtype=torch.float16)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, getitem, getitem_1, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


# ============ Eager Backward Implementation for Precision Testing ============

def eager_backward_flex_attention(query, key, value, grad_output, score_mod=None, block_mask=None):
    """
    Eager mode backward implementation for flex attention using PyTorch autograd.
    
    Args:
        query: Query tensor [B, H, S, D]
        key: Key tensor [B, H, S, D]
        value: Value tensor [B, H, S, D]
        grad_output: Gradient of output [B, H, S, D]
        score_mod: Score modification function (optional)
        block_mask: Block mask for sparse attention (optional)
    
    Returns:
        grad_query: Gradient of query [B, H, S, D]
        grad_key: Gradient of key [B, H, S, D]
        grad_value: Gradient of value [B, H, S, D]
    """
    # Clone tensors and enable gradients
    q = query.detach().clone().requires_grad_(True)
    k = key.detach().clone().requires_grad_(True)
    v = value.detach().clone().requires_grad_(True)
    
    # Forward pass using flex_attention
    from torch.nn.attention.flex_attention import flex_attention, _identity, noop_mask, create_block_mask
    
    if score_mod is None:
        score_mod = _identity
    if block_mask is None:
        S = query.shape[2]
        block_mask = create_block_mask(noop_mask, 1, 1, S, S, device=query.device)
    
    output = flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask)
    
    # Backward pass
    output.backward(grad_output)
    
    # Return gradients
    return q.grad, k.grad, v.grad


def compute_rmse(tensor1, tensor2):
    """
    Compute Root Mean Squared Error between two tensors.
    
    Args:
        tensor1: First tensor
        tensor2: Second tensor
    
    Returns:
        rmse: Root mean squared error value
    """
    return torch.sqrt(torch.mean(torch.square(tensor1 - tensor2)))


def precision_comparison_test():
    """
    Run precision comparison test between Triton and eager backward implementations.
    """
    print("\n" + "="*60)
    print("Precision Comparison: Triton vs Eager Backward (GPU Version)")
    print("="*60)
    
    # Test configuration
    B, H, S, D = 4, 8, 2048, 64
    dtype = torch.float16
    device = "cuda"
    
    print(f"\nTest Configuration:")
    print(f"  Batch size (B): {B}")
    print(f"  Num heads (H): {H}")
    print(f"  Sequence length (S): {S}")
    print(f"  Head dimension (D): {D}")
    print(f"  Data type: {dtype}")
    print(f"  Device: {device}")
    
    # Generate random input tensors
    query = torch.randn((B, H, S, D), dtype=dtype, device=device)
    key = torch.randn((B, H, S, D), dtype=dtype, device=device)
    value = torch.randn((B, H, S, D), dtype=dtype, device=device)
    grad_output = torch.randn((B, H, S, D), dtype=dtype, device=device)
    
    # Define score_mod and block_mask
    from torch.nn.attention.flex_attention import _identity, noop_mask, create_block_mask
    score_mod = _identity
    block_mask = create_block_mask(noop_mask, 1, 1, S, S, device=device)
    
    # Run Triton backward
    print("\nRunning Triton backward...")
    from torch._dynamo.testing import rand_strided
    
    # Prepare inputs for the compiled backward function
    primals_1 = query
    primals_2 = key
    primals_3 = value
    primals_4 = torch.randint(0, 16, (1, 1, 16, 16), dtype=torch.int32, device=device)
    primals_5 = torch.randint(0, 16, (1, 1, 16), dtype=torch.int32, device=device)
    primals_6 = torch.randint(0, 16, (1, 1, 16), dtype=torch.int32, device=device)
    primals_7 = torch.randint(0, 16, (1, 1, 16, 16), dtype=torch.int32, device=device)
    primals_8 = torch.randint(0, 16, (1, 1, 16), dtype=torch.int32, device=device)
    primals_9 = torch.randint(0, 16, (1, 1, 16, 16), dtype=torch.int32, device=device)
    primals_10 = torch.randint(0, 16, (1, 1, 16), dtype=torch.int32, device=device)
    primals_11 = torch.randint(0, 16, (1, 1, 16, 16), dtype=torch.int32, device=device)
    getitem = grad_output
    getitem_1 = torch.randn((B, H, S), dtype=torch.float32, device=device)
    tangents_1 = grad_output
    
    # Call the Triton backward function
    triton_grad_q, triton_grad_k, triton_grad_v, _, _, _, _, _, _, _, _ = call([
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, 
        primals_7, primals_8, primals_9, primals_10, primals_11, 
        getitem, getitem_1, tangents_1
    ])
    
    print("Triton backward completed")
    
    # Run eager backward
    print("\nRunning eager backward...")
    eager_grad_q, eager_grad_k, eager_grad_v = eager_backward_flex_attention(
        query, key, value, grad_output, score_mod, block_mask
    )
    print("Eager backward completed")
    
    # Compute errors for each gradient
    results = {}
    
    # Query gradient comparison
    print("\n--- Query Gradient (dQ) ---")
    q_error = torch.abs(triton_grad_q - eager_grad_q)
    results['query'] = {
        'max_error': q_error.max().item(),
        'min_error': q_error.min().item(),
        'mean_error': q_error.mean().item(),
        'rmse': compute_rmse(triton_grad_q, eager_grad_q).item()
    }
    print(f"Max Error:  {results['query']['max_error']:.6e}")
    print(f"Min Error:  {results['query']['min_error']:.6e}")
    print(f"Mean Error: {results['query']['mean_error']:.6e}")
    print(f"RMSE:       {results['query']['rmse']:.6e}")
    
    # Key gradient comparison
    print("\n--- Key Gradient (dK) ---")
    k_error = torch.abs(triton_grad_k - eager_grad_k)
    results['key'] = {
        'max_error': k_error.max().item(),
        'min_error': k_error.min().item(),
        'mean_error': k_error.mean().item(),
        'rmse': compute_rmse(triton_grad_k, eager_grad_k).item()
    }
    print(f"Max Error:  {results['key']['max_error']:.6e}")
    print(f"Min Error:  {results['key']['min_error']:.6e}")
    print(f"Mean Error: {results['key']['mean_error']:.6e}")
    print(f"RMSE:       {results['key']['rmse']:.6e}")
    
    # Value gradient comparison
    print("\n--- Value Gradient (dV) ---")
    v_error = torch.abs(triton_grad_v - eager_grad_v)
    results['value'] = {
        'max_error': v_error.max().item(),
        'min_error': v_error.min().item(),
        'mean_error': v_error.mean().item(),
        'rmse': compute_rmse(triton_grad_v, eager_grad_v).item()
    }
    print(f"Max Error:  {results['value']['max_error']:.6e}")
    print(f"Min Error:  {results['value']['min_error']:.6e}")
    print(f"Mean Error: {results['value']['mean_error']:.6e}")
    print(f"RMSE:       {results['value']['rmse']:.6e}")
    
    print("\n" + "="*60)
    
    # Summary
    print("\nPrecision Test Summary:")
    print(f"  Query gradient RMSE: {results['query']['rmse']:.6e}")
    print(f"  Key gradient RMSE:   {results['key']['rmse']:.6e}")
    print(f"  Value gradient RMSE: {results['value']['rmse']:.6e}")
    print("\nTest completed!")
    
    return results


if __name__ == "__main__":
    # Run precision comparison test
    try:
        results = precision_comparison_test()
    except Exception as e:
        print(f"\nError during precision comparison: {e}")
        import traceback
        traceback.print_exc()
        print("\nFalling back to benchmark mode...")
        from torch._inductor.wrapper_benchmark import compiled_module_main
        compiled_module_main('None', benchmark_compiled_module)

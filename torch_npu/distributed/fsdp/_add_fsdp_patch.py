from collections import defaultdict, OrderedDict
from itertools import chain
from typing import cast, Callable, Optional, Sequence

import torch
from torch import distributed as dist
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather, ReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    AllGatherResult,
    _get_all_gather_input_metadatas,
    _get_param_all_gather_inputs,
    foreach_all_gather_copy_out
)
from torch.distributed.fsdp._fully_shard._fsdp_common import compiled_autograd_enabled, TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam, ShardedState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup, AllGatherState
from torch.distributed.distributed_c10d import ReduceOp
from torch.distributed.tensor import DTensor
from torch.distributed.device_mesh import _get_device_handle
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    _get_dim0_padded_size,
    _raise_assert_with_print,
    _to_dtype_if_needed,
    FSDPMeshInfo
)
from torch.profiler import record_function
from torch.distributed.fsdp._fully_shard._fsdp_param import alloc_storage

from torch.distributed.fsdp._fully_shard._fsdp_collectives import _get_gradient_divide_factors, foreach_reduce_scatter_copy_in, _div_if_needed

import torch_npu


class FSDPMemCache:
    """
    A simple memory cache to reuse allocated tensors for FSDP collectives with LRU.

    Example:
        cache = FSDPMemCache(max_memory_gb=4.0)
        tensor1 = cache.allocate((1024, 512), torch.bfloat16, device=torch.device('cuda'))
        # use tensor1
        cache.free(tensor1)
    """
    def __init__(self, max_memory_gb: float = 4.0):
        self.max_bytes = max_memory_gb * 1024 ** 3
        self.current_bytes = 0
        # (shape, dtype, device) -> list[tensor]
        self.free_pool = defaultdict(list)
        # storage_ptr -> key: tensor may be reshaped/viewed, use storage ptr to track its allocate key
        self.ptr2key: dict[int, tuple] = dict()
        # storage_ptr -> key: only record tensors in pool
        self.lru = OrderedDict()

    def _get_storage_ptr(self, tensor: torch.Tensor) -> int:
        return tensor.storage().data_ptr()

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device
    ) -> torch.Tensor:
        key = (tuple(size), dtype, device)
        if self.free_pool[key]:
            tensor = self.free_pool[key].pop()
            storage_ptr = self._get_storage_ptr(tensor)
            self.lru.pop(storage_ptr, None)
            return tensor

        tensor = torch.empty(size, dtype=dtype, device=device)
        storage_ptr = self._get_storage_ptr(tensor)
        self.ptr2key[storage_ptr] = key
        self.current_bytes += tensor.element_size() * tensor.numel()
        self._evict_if_needed()
        return tensor

    def free(self, tensor: torch.Tensor):
        storage_ptr = self._get_storage_ptr(tensor)
        key = self.ptr2key.get(storage_ptr)
        if key is None:
            # debug
            print("[FSDPMemCache] Warning: free tensor not in cache")
            return

        # If tensor was reshaped/viewed, try to get a view with the original allocation shape
        src_shape = key[0]
        if tuple(tensor.size()) != src_shape:
            tensor = tensor.reshape(src_shape)
            if self._get_storage_ptr(tensor) != storage_ptr:
                # debug
                print("[FSDPMemCache] Warning: reshaped tensor has different storage ptr")

        self.free_pool[key].append(tensor)
        self.lru[storage_ptr] = key
        self.lru.move_to_end(storage_ptr)
        self._evict_if_needed()

    def clear(self):
        self.free_pool.clear()
        self.lru.clear()
        self.current_bytes = 0
        self.ptr2key.clear()

    def _evict_if_needed(self):
        # Evict least-recently-used tensors until under limit.
        while self.current_bytes > self.max_bytes and self.lru:
            storage_ptr, key = self.lru.popitem(last=False)
            tensor_list = self.free_pool.get(key)
            for tensor in tensor_list:
                if self._get_storage_ptr(tensor) == storage_ptr:
                    tensor_list.remove(tensor)
                    self.ptr2key.pop(storage_ptr, None)
                    self.current_bytes -= tensor.element_size() * tensor.numel()
                    break
                # debug
                print("[FSDPMemCache] Warning: evict tensor not found in pool")


_fsdp_mem_cache = FSDPMemCache()


def _patched_finalize_backward(self):
    self._wait_for_post_backward()
    for fsdp_param in self.fsdp_params:
        if fsdp_param.grad_offload_event is not None:
            fsdp_param.grad_offload_event.synchronize()
            fsdp_param.grad_offload_event = None
    if self._all_gather_result is not None:
        # If there was a mistargeted unshard without a corresponding wait,
        # then we wait here and clear the unshard
        event = self._all_gather_result.all_gather_event
        if event is not None:
            torch.npu.current_stream().wait_event(event)
        work = self._all_gather_result.all_gather_work
        if isinstance(work, dist.distributed_c10d.Work):
            work.wait()
        self._all_gather_result = None
    self._post_forward_indices.clear()


def _patched_get_param_all_gather_inputs(
    fsdp_params: list[FSDPParam],
) -> list[list[torch.Tensor]]:
    if compiled_autograd_enabled():
        return [fsdp_param.all_gather_inputs for fsdp_param in fsdp_params]

    # Intentionally try to run a fast-path that bypasses abstractions for the
    # common FSDP case of bf16/fp32 mixed precision in order to use foreach
    # copy for lower CPU overhead and more efficient copying in eager
    def use_foreach_copy(fsdp_param: FSDPParam) -> bool:
        return (
            fsdp_param.param_dtype is not None
            and not fsdp_param.offload_to_cpu
            and not hasattr(fsdp_param._sharded_local_tensor, "fsdp_pre_all_gather")
        )

    param_all_gather_inputs: list[list[torch.Tensor]] = [[] for _ in fsdp_params]
    foreach_copy_indices: list[int] = []
    foreach_copy_inputs: list[torch.Tensor] = []
    foreach_copy_input_numels: list[int] = []

    # 1st pass: for foreach-copy parameters, get inputs and metadata for the
    # foreach copy, and for the others, actually get their all-gather inputs
    for i, fsdp_param in enumerate(fsdp_params):
        if use_foreach_copy(fsdp_param):
            foreach_copy_indices.append(i)
            all_gather_input = (
                fsdp_param._sharded_param_data
                if fsdp_param.sharded_state == ShardedState.SHARDED
                else cast(torch.Tensor, fsdp_param._sharded_post_forward_param_data)
            )
            foreach_copy_inputs.append(all_gather_input)
            foreach_copy_input_numels.append(all_gather_input.numel())
        else:
            param_all_gather_inputs[i] = fsdp_param.all_gather_inputs

    # 2nd pass: use foreach copy to compute the remaining all-gather inputs
    if foreach_copy_inputs:
        fsdp_param_0 = fsdp_params[foreach_copy_indices[0]]
        param_dtype, device = fsdp_param_0.param_dtype, fsdp_param_0.device
        flat_foreach_copy_input = torch.empty(
            (sum(foreach_copy_input_numels),), device=device, dtype=param_dtype
        )
        splits = torch.split(flat_foreach_copy_input, foreach_copy_input_numels)
        # patch in npu: set non_blocking=True
        if splits[0].device == foreach_copy_inputs[0].device:
            torch._foreach_copy_(splits, foreach_copy_inputs, non_blocking=True)
        else:
            torch._foreach_copy_(splits, foreach_copy_inputs)
        for i, split in zip(foreach_copy_indices, splits):
            param_all_gather_inputs[i] = [split]

    return param_all_gather_inputs


def _patched_all_gather_copy_in(
    all_gather_inputs: list[torch.Tensor],
    all_gather_output: torch.Tensor,
    inp_split_sizes: list[int],
    all_gather_input_numel: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_gather_input = all_gather_output.narrow(
        0, all_gather_input_numel * rank, all_gather_input_numel
    )
    foreach_copy_dsts = torch.split(all_gather_input, inp_split_sizes)
    with torch.no_grad():
        # patch in npu: set non_blocking=True
        if foreach_copy_dsts[0].device == all_gather_inputs[0].device:
            torch._foreach_copy_(foreach_copy_dsts, all_gather_inputs, non_blocking=True)
        else:
            torch._foreach_copy_(foreach_copy_dsts, all_gather_inputs)
    return all_gather_input, all_gather_output


# @torch.no_grad()
# def _patched_foreach_all_gather_copy_out(
#     all_gather_result: AllGatherResult,
#     fsdp_params: list[FSDPParam],
#     group: dist.ProcessGroup,
#     *,
#     use_cache: bool = False,
# ) -> None:
#     (
#         all_gather_output,
#         all_gather_event,
#         all_gather_work,
#         param_all_gather_input_dtypes,
#         param_all_gather_input_numels,
#         all_gather_input_split_sizes,
#     ) = all_gather_result
#     _dtype, device = all_gather_output.dtype, all_gather_output.device
#     device_handle = _get_device_handle(device.type)
#     if all_gather_event is not None:  # sync op
#         device_handle.current_stream().wait_event(all_gather_event)
#     if isinstance(all_gather_work, dist.distributed_c10d.Work):  # async op
#         all_gather_work.wait()
#     world_size, device = group.size(), all_gather_output.device

#     split_with_sizes_out: list[torch.Tensor] = []
#     shard_i_copy_infos: list[tuple[FSDPParam, list[torch.Tensor]]] = []
#     for all_gather_input_numels, all_gather_input_dtypes, fsdp_param in zip(
#         param_all_gather_input_numels, param_all_gather_input_dtypes, fsdp_params
#     ):
#         # NOTE: Under compile, make sure we always recreate all_gather_outputs
#         # per AllGather. See [Note: Invariants for torch.compile Traceable FSDP2].
#         force_recreate = compiled_autograd_enabled()
#         fsdp_param.init_all_gather_outputs(
#             all_gather_input_numels,
#             all_gather_input_dtypes,
#             world_size,
#             device,
#             force_recreate=force_recreate,
#         )
#         if not force_recreate:
#             fsdp_param.alloc_all_gather_outputs()
#         param_all_gather_outputs = fsdp_param.all_gather_outputs
#         if fsdp_param.fsdp_placement.dim != 0:
#             # Copy to a temporary and then chunk-cat into the final all-gather
#             # output tensors
#             param_all_gather_outputs = [
#                 torch.empty_like(t) for t in param_all_gather_outputs
#             ]
#             shard_i_copy_infos.append((fsdp_param, param_all_gather_outputs))
#         split_with_sizes_out.extend(param_all_gather_outputs)

#     all_gather_output = all_gather_output.view(world_size, -1)
#     if all_gather_output.dtype == torch.uint8:
#         out = [t.view(world_size, -1).view(torch.uint8) for t in split_with_sizes_out]
#     else:
#         out = [t.view(world_size, -1) for t in split_with_sizes_out]

#     # only avoid VC bump if we are not in inference mode
#     if torch._dynamo.is_compiling():
#         # For torch.compile, we turn off inference_mode for fake tensor
#         # propagation, and therefore graph break on is_inference. For `compile`,
#         # we don't care about VCs, so just skip the optimization.
#         non_inference_outs = []
#     else:
#         non_inference_outs = [o for o in out if not o.is_inference()]

#     if len(non_inference_outs) > 0:
#         with torch.autograd._unsafe_preserve_version_counter(tuple(non_inference_outs)):
#             torch.ops.fsdp.split_with_sizes_copy(
#                 all_gather_output, all_gather_input_split_sizes, dim=1, out=out
#             )
#     else:
#         torch.ops.fsdp.split_with_sizes_copy(
#             all_gather_output, all_gather_input_split_sizes, dim=1, out=out
#         )
#     # modify: free to the memory cache for reuse
#     if use_cache:
#         _fsdp_mem_cache.free(all_gather_output)

#     for fsdp_param, param_all_gather_outputs in shard_i_copy_infos:
#         # Chunk-cat from the temporary to the final all-gather output tensors
#         shard_dim = fsdp_param.fsdp_placement.dim

#         with torch.autograd._unsafe_preserve_version_counter(
#             tuple(fsdp_param.all_gather_outputs)
#         ):
#             for param_all_gather_output, target_all_gather_output in zip(
#                 param_all_gather_outputs, fsdp_param.all_gather_outputs
#             ):
#                 padded_sharded_size = (
#                     fsdp_param.padded_sharded_param_size
#                     if fsdp_param.sharded_state == ShardedState.SHARDED
#                     else cast(
#                         torch.Tensor, fsdp_param._sharded_post_forward_param_data
#                     ).size()
#                 )
#                 pre_param_size = list(padded_sharded_size)
#                 pre_param_size[0] *= world_size
#                 chunks = torch.chunk(
#                     param_all_gather_output.view(pre_param_size), world_size, dim=0
#                 )
#                 post_param_size = list(padded_sharded_size)
#                 post_param_size[shard_dim] *= world_size
#                 cat_out = target_all_gather_output.view(post_param_size)
#                 torch.cat(chunks, dim=shard_dim, out=cat_out)


@torch.no_grad()
def _patched_foreach_all_gather(
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    async_op: bool,
    all_gather_copy_in_stream: torch.Stream,
    all_gather_stream: torch.Stream,
    device: torch.device,
    all_gather_comm: AllGather,
    *,
    use_cache: bool = False,
) -> AllGatherResult | None:
    world_size, rank = group.size(), group.rank()
    device_handle = _get_device_handle(device.type)
    with device_handle.stream(all_gather_copy_in_stream):
        # TODO: cache for inputs
        param_all_gather_inputs = _get_param_all_gather_inputs(fsdp_params)
        (
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            dtype,
        ) = _get_all_gather_input_metadatas(param_all_gather_inputs)
        if dtype == torch.uint8:
            all_gather_inputs = [
                t.view(torch.uint8) for ts in param_all_gather_inputs for t in ts
            ]
        else:
            all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
        inp_split_sizes = [t.numel() for t in all_gather_inputs]
        all_gather_input_numel = sum(inp_split_sizes)
        # modify: allocate from memory cache to reduce memory fragmentation
        if use_cache:
            all_gather_output = _fsdp_mem_cache.allocate(
                (all_gather_input_numel * world_size,), dtype=dtype, device=device
            )
        else:
            all_gather_output = all_gather_comm.allocate(
                (all_gather_input_numel * world_size,), dtype=dtype, device=device
            )
        all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
            all_gather_inputs,
            all_gather_output,
            inp_split_sizes,
            all_gather_input_numel,
            rank,
        )
        # TODO: cache for inputs
        del param_all_gather_inputs
    all_gather_stream.wait_stream(all_gather_copy_in_stream)
    with device_handle.stream(all_gather_stream):
        all_gather_work = all_gather_comm(
            output_tensor=all_gather_output,
            input_tensor=all_gather_input,
            group=group,
            async_op=async_op,
        )
        all_gather_event = all_gather_stream.record_event()
        return AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            inp_split_sizes,
        )

def _patched_wait_for_unshard(self):
    """
    1. In forward with implicit prefetching, to overlap the current copy-out
    with the next all-gather, we save a reference to the current all-gather
    result to free after the next copy-out.
    2. Otherwise (explicit prefetching or in backward), we free the
    all-gather result immediately after the current copy-out since we can
    already overlap the current copy-out with the previous reduce-scatter.
    """
    if not self._all_gather_result:
        return  # no preceding unshard
    async_op = self._all_gather_result.all_gather_work is not None
    if self._training_state == TrainingState.FORWARD:  # implicit prefetch
        if prev_all_gather_state := self.comm_ctx.all_gather_state:
            self._wait_all_gather_streams_on_event(prev_all_gather_state.event)
            # modify
            if prev_all_gather_state.use_cache:
                all_gather_output = prev_all_gather_state.all_gather_result.all_gather_output
                _fsdp_mem_cache.free(all_gather_output)
            self.comm_ctx.all_gather_state = None  # free the all-gather result
    if isinstance(self.mesh_info, FSDPMeshInfo):
        world_size = self._all_gather_process_group.size()
    else:
        world_size = 1
    if world_size == 1:
        # directly initialize unsharded parameters from sharded parameters

        for fsdp_param in self.fsdp_params:
            # Use all_gather_inputs which already handles conversion to param_dtype
            # This is consistent with the world_size > 1 path
            all_gather_input = fsdp_param.all_gather_inputs[0]

            # Make sure the all_gather_outputs has proper storage size before using it
            # First ensure we have at least one tensor in all_gather_outputs
            fsdp_param.init_all_gather_outputs(
                [all_gather_input.numel()],
                [all_gather_input.dtype],
                world_size,
                self.device,
                force_recreate=False,
            )

            tensor = fsdp_param.all_gather_outputs[0]
            alloc_storage(tensor)

            # find alternative way to check if tensor.is_inference
            with torch.autograd._unsafe_preserve_version_counter(tensor):
                tensor.copy_(all_gather_input)

    else:
        with record_function(self._with_fqn("FSDP::all_gather_copy_out")):
            foreach_all_gather_copy_out(
                self._all_gather_result,
                self.fsdp_params,
                self._all_gather_process_group,
            )

    for fsdp_param in self.fsdp_params:
        fsdp_param.init_unsharded_param()

    self._to_unsharded()
    all_gather_copy_out_event = self.device_handle.Event()
    all_gather_copy_out_event.record()

    # modify
    if (
        not async_op
        and self._training_state == TrainingState.FORWARD
        and world_size > 1
    ):
        # Defer free to allow for overlap of this copy-out with next
        # all-gather collective
        self.comm_ctx.all_gather_state = AllGatherState(
            self._all_gather_result, all_gather_copy_out_event,
            use_cache=id(self) in torch.distributed.fsdp._fully_shard._fsdp_param_group._cached_ids
        )
    else:
        self._wait_all_gather_streams_on_event(all_gather_copy_out_event)
        if id(self) in torch.distributed.fsdp._fully_shard._fsdp_param_group._cached_ids:
            _fsdp_mem_cache.free(self._all_gather_result.all_gather_output)

    self._all_gather_result = None  # free unless saved in `all_gather_state`

@torch.no_grad()
def _patched_foreach_reduce(
    fsdp_params: list[FSDPParam],
    unsharded_grads: list[torch.Tensor],
    reduce_scatter_group: dist.ProcessGroup,
    reduce_scatter_stream: torch.Stream,
    reduce_scatter_comm: ReduceScatter,
    orig_dtype: Optional[torch.dtype],
    reduce_dtype: Optional[torch.dtype],
    device: torch.device,
    gradient_divide_factor: Optional[float],
    all_reduce_group: Optional[dist.ProcessGroup],  # not `None` iff HSDP
    all_reduce_stream: torch.Stream,
    all_reduce_grads: bool,
    partial_reduce_output: Optional[torch.Tensor],  # only used for HSDP
    all_reduce_hook: Optional[Callable[[torch.Tensor], None]],
    force_sum_reduction_for_comms: bool = False,
    *,
    use_cache: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Event,
    torch.Event,
    Optional[torch.Tensor],
    Optional[torch.Event],
    Optional[torch.Tensor],
]:
    """
    ``unsharded_grads`` owns the references to the gradients computed by
    autograd, so clearing the list frees the gradients.
    """
    grad_dtypes = {grad.dtype for grad in unsharded_grads}
    if len(grad_dtypes) != 1:
        # Check this at runtime since it could be a real runtime error if e.g.
        # fp8 weights do not produce the correct higher precision gradients
        _raise_assert_with_print(
            f"FSDP reduce-scatter expects uniform gradient dtype but got {grad_dtypes}"
        )
    grad_dtype = unsharded_grads[0].dtype
    reduce_dtype = reduce_dtype or grad_dtype
    (predivide_factor, postdivide_factor, reduce_scatter_op, all_reduce_op) = (
        _get_gradient_divide_factors(
            reduce_scatter_group,
            all_reduce_group,
            reduce_dtype,
            device.type,
            gradient_divide_factor,
            force_sum_reduction_for_comms,
        )
    )
    world_size = reduce_scatter_group.size()
    for i, (fsdp_param, unsharded_grad) in enumerate(zip(fsdp_params, unsharded_grads)):
        if (shard_dim := fsdp_param.fsdp_placement.dim) == 0:
            continue
        assert unsharded_grad.size(shard_dim) % world_size == 0, (
            f"Shard({shard_dim}) requires even sharding: {unsharded_grad.size()=} {world_size=}"
        )
        chunks = torch.chunk(unsharded_grad, world_size, dim=shard_dim)
        unsharded_grads[i] = torch.cat(chunks, dim=0)
    padded_unsharded_sizes = tuple(
        _get_dim0_padded_size(grad.size(), world_size) for grad in unsharded_grads
    )
    reduce_scatter_input_numel = sum(s.numel() for s in padded_unsharded_sizes)
    reduce_scatter_output_numel = reduce_scatter_input_numel // world_size
    # modify: allocate from memory cache to reduce memory fragmentation
    if use_cache:
        reduce_scatter_input = _fsdp_mem_cache.allocate(
            (reduce_scatter_input_numel,),
            dtype=reduce_dtype,
            device=device,
        )
    else:
        reduce_scatter_input = reduce_scatter_comm.allocate(
            (reduce_scatter_input_numel,),
            dtype=reduce_dtype,
            device=device,
        )
    device_handle = _get_device_handle(device.type)
    foreach_reduce_scatter_copy_in(unsharded_grads, reduce_scatter_input, world_size)
    current_stream = device_handle.current_stream()
    # Only after the copy-in finishes can we free the gradients
    unsharded_grads.clear()
    reduce_scatter_stream.wait_stream(current_stream)
    all_reduce_input = None
    all_reduce_event = None
    with device_handle.stream(reduce_scatter_stream):
        # TODO: cache for output
        reduce_output = reduce_scatter_comm.allocate(
            (reduce_scatter_output_numel,),
            dtype=reduce_dtype,
            device=device,
        )
        _div_if_needed(reduce_scatter_input, predivide_factor)
        if reduce_scatter_op == ReduceOp.PREMUL_SUM:
            factor = 1.0 / reduce_scatter_op.__getstate__()[1]
            _div_if_needed(reduce_scatter_input, factor)
            reduce_scatter_op = ReduceOp.SUM
        reduce_scatter_comm(
            output_tensor=reduce_output,
            input_tensor=reduce_scatter_input,
            group=reduce_scatter_group,
            op=reduce_scatter_op,
        )
        # modify: free input buffer to memory cache for reuse
        if use_cache:
            _fsdp_mem_cache.free(reduce_scatter_input)
        reduce_scatter_event = reduce_scatter_stream.record_event()
        post_reduce_stream = reduce_scatter_stream
        if all_reduce_group is not None:  # HSDP
            # Accumulations must run in the reduce-scatter stream
            if not all_reduce_grads:
                if partial_reduce_output is not None:
                    partial_reduce_output += reduce_output
                else:
                    partial_reduce_output = reduce_output
                return (
                    reduce_scatter_input,
                    reduce_scatter_event,
                    post_reduce_stream.record_event(),
                    all_reduce_input,
                    all_reduce_event,
                    partial_reduce_output,
                )
            if partial_reduce_output is not None:
                reduce_output += partial_reduce_output
            post_reduce_stream = all_reduce_stream
            all_reduce_stream.wait_stream(reduce_scatter_stream)
            with device_handle.stream(all_reduce_stream):
                dist.all_reduce(
                    reduce_output,
                    group=all_reduce_group,
                    op=all_reduce_op,
                )
                all_reduce_input = reduce_output
                all_reduce_event = all_reduce_stream.record_event()
    # -- END: ops in reduce_scatter stream

    if all_reduce_hook is not None:
        # Execute user-specified all reduce hook.
        # If native HSDP is used, this is executed after the HSDP all reduce.
        # If 1-d FSDP is used, this is executed post reduce-scatter.
        post_reduce_stream = all_reduce_stream
        all_reduce_stream.wait_stream(reduce_scatter_stream)
        with device_handle.stream(all_reduce_stream):
            all_reduce_hook(reduce_output)
    # -- END: ops post reduce_scatter

    with device_handle.stream(post_reduce_stream):
        _div_if_needed(reduce_output, postdivide_factor)
        reduce_output = _to_dtype_if_needed(reduce_output, orig_dtype)
        # View out and accumulate sharded gradients
        flat_grad_offset = 0  # [0, reduce_scatter_output_numel - 1]
        for padded_unsharded_size, fsdp_param in zip(
            padded_unsharded_sizes, fsdp_params
        ):
            # Assume even sharding for Shard(i), i > 0; otherwise would require
            # copy-out for contiguous strides
            # TODO: cache for output
            new_sharded_grad = torch.as_strided(
                reduce_output,
                size=fsdp_param.sharded_size,
                stride=fsdp_param.contiguous_sharded_stride,
                storage_offset=flat_grad_offset,
            )
            to_accumulate_grad = fsdp_param.sharded_param.grad is not None
            if fsdp_param.offload_to_cpu:
                # Only overlap the D2H copy (copying to pinned memory) if not
                # accumulating gradients since the CPU add kernel depends on
                # the copy result and we cannot run the add as a callback
                non_blocking = fsdp_param.pin_memory and not to_accumulate_grad
                # Since the GPU sharded gradient is allocated in the RS stream,
                # we can free it here by not keeping a ref without waiting for
                # the D2H copy since future RS-stream ops run after the copy
                new_sharded_grad = new_sharded_grad.to(
                    torch.device("cpu"), non_blocking=non_blocking
                )
                if non_blocking:
                    # Record an event on which to block the CPU thread to
                    # ensure that the D2H copy finishes before the optimizer
                    fsdp_param.grad_offload_event = post_reduce_stream.record_event()
            if to_accumulate_grad:
                assert isinstance(fsdp_param.sharded_param.grad, DTensor)
                fsdp_param.sharded_param.grad._local_tensor += new_sharded_grad
            else:
                new_sharded_dtensor_grad = fsdp_param.to_sharded_dtensor(
                    new_sharded_grad
                )
                fsdp_param.sharded_param.grad = new_sharded_dtensor_grad
            if not compiled_autograd_enabled():
                for hook in (
                    getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", {})
                    or {}
                ).values():
                    hook(fsdp_param.sharded_param)
            padded_sharded_numel = padded_unsharded_size.numel() // world_size
            flat_grad_offset += padded_sharded_numel
        post_reduce_event = post_reduce_stream.record_event()
    # The RS output is allocated in the RS stream and used in the default
    # stream (for optimizer). To ensure its memory is not reused for later
    # RSs, we do not need extra synchronization since the sharded parameters
    # hold refs through the end of backward.
    return (
        reduce_scatter_input,
        reduce_scatter_event,
        post_reduce_event,
        all_reduce_input,
        all_reduce_event,
        None,
    )


def _apply_fsdp_patch():
    FSDPParamGroup.finalize_backward = _patched_finalize_backward
    torch.distributed.fsdp._fully_shard._fsdp_collectives._get_param_all_gather_inputs \
        = _patched_get_param_all_gather_inputs
    torch.ops.fsdp.all_gather_copy_in = _patched_all_gather_copy_in
    # torch.distributed.fsdp._fully_shard._fsdp_collectives.foreach_all_gather_copy_out = _patched_foreach_all_gather_copy_out
    torch.distributed.fsdp._fully_shard._fsdp_collectives.foreach_all_gather = _patched_foreach_all_gather
    torch.distributed.fsdp._fully_shard._fsdp_collectives.foreach_reduce = _patched_foreach_reduce
    # _fsdp_param_group imported these functions before patching
    # torch.distributed.fsdp._fully_shard._fsdp_param_group.foreach_all_gather_copy_out = _patched_foreach_all_gather_copy_out
    torch.distributed.fsdp._fully_shard._fsdp_param_group.foreach_all_gather = _patched_foreach_all_gather
    torch.distributed.fsdp._fully_shard._fsdp_param_group.foreach_reduce = _patched_foreach_reduce
    torch.distributed.fsdp._fully_shard._fsdp_param_group.FSDPParamGroup.wait_for_unshard = _patched_wait_for_unshard

    torch.distributed.fsdp._fully_shard._fsdp_param_group._cached_ids = set()
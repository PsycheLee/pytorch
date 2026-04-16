from collections import defaultdict
from functools import reduce
from itertools import chain
import os
from typing import cast, Optional, Sequence, Union
import operator

import torch
from torch import distributed as dist
from torch.distributed.fsdp import fully_shard as torch_fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_collectives, _fsdp_param_group
from torch.distributed.fsdp._fully_shard._fsdp_common import compiled_autograd_enabled, TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam, ShardedState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
from torch.distributed.tensor import DTensor

import torch_npu


_FSDP_ENHANCE_PATCH_APPLIED = False
_ORIG_FOREACH_ALL_GATHER = _fsdp_collectives.foreach_all_gather


class FSDPMemCache:
    def __init__(self):
        self.buffers = defaultdict(list) # dtype -> buffer list
        self.used = defaultdict(list)    # dtype -> bool list

    def _get_storage_ptr(self, tensor: torch.Tensor) -> int:
        return tensor.storage().data_ptr()

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device
    ) -> torch.Tensor:
        buffer_list = self.buffers[dtype]
        used = self.used[dtype]
        for i, buffer in enumerate(buffer_list):
            if not used[i]:
                needed_numel = reduce(operator.mul, size)
                if buffer.numel() < needed_numel:
                    buffer = torch.empty(size, dtype=dtype, device=device)
                    buffer_list[i] = buffer
                used[i] = True
                return buffer[:needed_numel].view(size)

        buffer = torch.empty(size, dtype=dtype, device=device)
        buffer_list.append(buffer)
        used.append(True)
        return buffer

    def free(self, tensor: torch.Tensor):
        # if tensor is not from this cache, do nothing
        buffer_list = self.buffers[tensor.dtype]
        storage_ptr = self._get_storage_ptr(tensor)
        for i, buffer in enumerate(buffer_list):
            if self._get_storage_ptr(buffer) == storage_ptr:
                self.used[tensor.dtype][i] = False
                return

    def clear(self):
        self.buffers.clear()
        self.used.clear()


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


def _patched_fsdp_param_group_init(original_func):
    def wrapper(self, *args, **kwargs):
        original_func(self, *args, **kwargs)
        # set _use_mem_cache flags
        use_mem_cache = bool(
            self.modules and getattr(self.modules[0], "_use_mem_cache", False)
        )
        self._all_gather_comm._use_mem_cache = use_mem_cache
        self._reduce_scatter_comm._use_mem_cache = use_mem_cache

        self._use_flat_param_buffer = bool(
            self.modules and getattr(self.modules[0], "_use_flat_param_buffer", False)
        )
        self._flat_param_buffer: torch.Tensor | None = None
        self._flat_cast_buffer: torch.Tensor | None = None
        self._flat_valid = False
        self._flat_checked = False
        self._flat_eligible = False
        self._flat_numels: list[int] | None = None
        self._flat_total_numel = 0
        self._flat_input_dtype: torch.dtype | None = None
        self._flat_param_all_gather_input_dtypes: list[list[torch.dtype]] | None = None
        self._flat_param_all_gather_input_numels: list[list[int]] | None = None
        self._flat_all_gather_input_split_sizes: list[int] | None = None
        self._flat_ready_event: torch.Event | None = None
        for fsdp_param in self.fsdp_params:
            fsdp_param._flat_owner = self
    return wrapper


def _patched_fsdp_param_group_lazy_init(original_func):
    def wrapper(self, *args, **kwargs):
        original_func(self, *args, **kwargs)
        _ensure_flat_buffer(self)
    return wrapper


def _get_flat_owner(
    fsdp_params: list[FSDPParam],
) -> FSDPParamGroup | None:
    if not fsdp_params:
        return None
    return cast(FSDPParamGroup | None, getattr(fsdp_params[0], "_flat_owner", None))


def _get_expected_flat_input_dtype(
    fsdp_params: list[FSDPParam],
) -> torch.dtype | None:
    if not fsdp_params:
        return None
    if any(fsdp_param.param_dtype is not None for fsdp_param in fsdp_params):
        first_param_dtype = fsdp_params[0].param_dtype
        if first_param_dtype is None:
            return None
        if any(fsdp_param.param_dtype != first_param_dtype for fsdp_param in fsdp_params):
            return None
        return first_param_dtype
    first_dtype = fsdp_params[0]._sharded_param_data.dtype
    if any(fsdp_param._sharded_param_data.dtype != first_dtype for fsdp_param in fsdp_params):
        return None
    return first_dtype


def _can_init_flat_buffer(
    param_group: FSDPParamGroup | None,
) -> bool:
    if param_group is None:
        return False
    if not getattr(param_group, "_use_flat_param_buffer", False):
        return False
    if compiled_autograd_enabled():
        return False
    fsdp_params = param_group.fsdp_params
    if len(fsdp_params) == 0:
        return False
    if _get_expected_flat_input_dtype(fsdp_params) is None:
        return False
    for fsdp_param in fsdp_params:
        if fsdp_param.sharded_state != ShardedState.SHARDED:
            return False
        if fsdp_param.offload_to_cpu:
            return False
        if type(fsdp_param._sharded_param_data) is not torch.Tensor:
            return False
        if fsdp_param._sharded_param_data.is_meta:
            return False
        if not isinstance(fsdp_param.sharded_param, DTensor):
            return False
        if hasattr(fsdp_param._sharded_local_tensor, "fsdp_pre_all_gather") or hasattr(
            fsdp_param._sharded_local_tensor, "fsdp_post_all_gather"
        ):
            return False
    return True


def _refresh_flat_buffer_eligibility(param_group: FSDPParamGroup | None) -> bool:
    if param_group is None:
        return False
    param_group._flat_eligible = _can_init_flat_buffer(param_group)
    param_group._flat_checked = True
    return param_group._flat_eligible


def _invalidate_flat_buffer(param_group: FSDPParamGroup | None) -> None:
    if param_group is None:
        return
    param_group._flat_valid = False
    param_group._flat_checked = False
    param_group._flat_eligible = False
    param_group._flat_param_buffer = None
    param_group._flat_cast_buffer = None
    param_group._flat_numels = None
    param_group._flat_total_numel = 0
    param_group._flat_input_dtype = None
    param_group._flat_param_all_gather_input_dtypes = None
    param_group._flat_param_all_gather_input_numels = None
    param_group._flat_all_gather_input_split_sizes = None
    param_group._flat_ready_event = None


def _is_flat_buffer_ready(param_group: FSDPParamGroup) -> bool:
    if not param_group._flat_valid:
        return False
    if param_group._flat_param_buffer is None:
        return False
    if (
        param_group._flat_numels is None
        or param_group._flat_input_dtype is None
        or param_group._flat_param_all_gather_input_dtypes is None
        or param_group._flat_param_all_gather_input_numels is None
        or param_group._flat_all_gather_input_split_sizes is None
    ):
        return False
    if param_group._flat_total_numel != param_group._flat_param_buffer.numel():
        return False
    if (
        param_group._flat_cast_buffer is not None
        and param_group._flat_cast_buffer.numel() != param_group._flat_total_numel
    ):
        return False
    return True


def _init_flat_buffer(param_group: FSDPParamGroup) -> bool:
    if not _can_init_flat_buffer(param_group):
        _invalidate_flat_buffer(param_group)
        param_group._flat_checked = True
        param_group._flat_eligible = False
        return False
    fsdp_params = param_group.fsdp_params
    flat_numels = [fsdp_param._sharded_param_data.numel() for fsdp_param in fsdp_params]
    flat_total_numel = sum(flat_numels)
    flat_orig_dtype = fsdp_params[0]._sharded_param_data.dtype
    flat_input_dtype = _get_expected_flat_input_dtype(fsdp_params)
    if flat_input_dtype is None:
        _invalidate_flat_buffer(param_group)
        param_group._flat_checked = True
        param_group._flat_eligible = False
        return False

    flat_buffer = torch.empty(flat_total_numel, dtype=flat_orig_dtype, device=param_group.device)
    offset = 0
    for fsdp_param, numel in zip(fsdp_params, flat_numels):
        old_sharded_param_data = fsdp_param._sharded_param_data
        flat_slice = flat_buffer.narrow(0, offset, numel)
        if numel > 0:
            flat_slice.copy_(old_sharded_param_data, non_blocking=True)
        fsdp_param._sharded_param_data = flat_slice
        shard_dim = fsdp_param.fsdp_placement.dim
        local_shard_length = (
            fsdp_param.sharded_size[shard_dim] if fsdp_param._sharded_param_data.numel() > 0 else 0
        )
        padded_local_tensor = flat_slice.view(fsdp_param.padded_sharded_param_size)
        cast(DTensor, fsdp_param.sharded_param)._local_tensor = padded_local_tensor.narrow(
            dim=shard_dim,
            start=0,
            length=local_shard_length,
        )
        offset += numel

    flat_cast_buffer = None
    if flat_input_dtype != flat_orig_dtype:
        flat_cast_buffer = torch.empty(
            flat_total_numel, dtype=flat_input_dtype, device=param_group.device
        )
    flat_param_all_gather_input_dtypes = [[flat_input_dtype] for _ in fsdp_params]
    flat_param_all_gather_input_numels = [[numel] for numel in flat_numels]
    flat_all_gather_input_split_sizes = list(flat_numels)

    param_group._flat_param_buffer = flat_buffer
    param_group._flat_cast_buffer = flat_cast_buffer
    param_group._flat_numels = flat_numels
    param_group._flat_total_numel = flat_total_numel
    param_group._flat_input_dtype = flat_input_dtype
    param_group._flat_param_all_gather_input_dtypes = flat_param_all_gather_input_dtypes
    param_group._flat_param_all_gather_input_numels = flat_param_all_gather_input_numels
    param_group._flat_all_gather_input_split_sizes = flat_all_gather_input_split_sizes
    param_group._flat_valid = True
    param_group._flat_checked = True
    param_group._flat_eligible = True
    param_group._flat_ready_event = param_group.device_handle.current_stream().record_event()
    return True


def _ensure_flat_buffer(param_group: FSDPParamGroup | None) -> tuple[bool, bool]:
    if param_group is None or not getattr(param_group, "_use_flat_param_buffer", False):
        return False, False
    if _is_flat_buffer_ready(param_group):
        return True, False
    if not param_group._flat_checked and not _refresh_flat_buffer_eligibility(param_group):
        return False, False
    if not param_group._flat_eligible:
        return False, False
    return _init_flat_buffer(param_group), True


def _get_flat_all_gather_metadata(
    param_group: FSDPParamGroup,
) -> tuple[list[list[torch.dtype]], list[list[int]], torch.dtype, list[int], int]:
    if (
        param_group._flat_input_dtype is None
        or param_group._flat_param_all_gather_input_dtypes is None
        or param_group._flat_param_all_gather_input_numels is None
        or param_group._flat_all_gather_input_split_sizes is None
    ):
        raise AssertionError("Expected flat all-gather metadata to be initialized")
    return (
        param_group._flat_param_all_gather_input_dtypes,
        param_group._flat_param_all_gather_input_numels,
        param_group._flat_input_dtype,
        param_group._flat_all_gather_input_split_sizes,
        param_group._flat_total_numel,
    )


def _get_flat_direct_input(
    param_group: FSDPParamGroup,
    dtype: torch.dtype,
) -> torch.Tensor:
    flat_src = param_group._flat_param_buffer
    if flat_src is None:
        raise AssertionError("Expected flat_param_buffer for direct-input all-gather")
    if flat_src.dtype == dtype:
        return flat_src
    flat_cast_buffer = param_group._flat_cast_buffer
    if (
        flat_cast_buffer is None
        or flat_cast_buffer.dtype != dtype
        or flat_cast_buffer.device != flat_src.device
        or flat_cast_buffer.numel() != flat_src.numel()
    ):
        flat_cast_buffer = torch.empty_like(flat_src, dtype=dtype, device=flat_src.device)
        param_group._flat_cast_buffer = flat_cast_buffer
    flat_cast_buffer.copy_(flat_src, non_blocking=True)
    return flat_cast_buffer


def _patched_reset_sharded_param(original_func):
    def wrapper(self, *args, **kwargs):
        original_func(self, *args, **kwargs)
        _invalidate_flat_buffer(getattr(self, "_flat_owner", None))

    return wrapper


@torch.no_grad()
def _patched_foreach_all_gather1(
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    async_op: bool,
    all_gather_copy_in_stream: torch.Stream,
    all_gather_stream: torch.Stream,
    device: torch.device,
    all_gather_comm,
):
    world_size, rank = group.size(), group.rank()
    device_handle = _fsdp_collectives._get_device_handle(device.type)
    with device_handle.stream(all_gather_copy_in_stream):
        param_group = _get_flat_owner(fsdp_params)
        flat_buffer_ready, _ = _ensure_flat_buffer(param_group)
        if flat_buffer_ready:
            if param_group is None or param_group._flat_param_buffer is None:
                raise AssertionError("Expected flat buffer owner and buffer for flat all-gather")
            if param_group._flat_ready_event is not None:
                all_gather_copy_in_stream.wait_event(param_group._flat_ready_event)
                param_group._flat_ready_event = None
            (
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                dtype,
                inp_split_sizes,
                all_gather_input_numel,
            ) = _get_flat_all_gather_metadata(param_group)
        else:
            param_all_gather_inputs = _fsdp_collectives._get_param_all_gather_inputs(fsdp_params)
            (
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                dtype,
            ) = _fsdp_collectives._get_all_gather_input_metadatas(param_all_gather_inputs)
            if dtype == torch.uint8:
                all_gather_inputs = [
                    t.view(torch.uint8) for ts in param_all_gather_inputs for t in ts
                ]
            else:
                all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
            inp_split_sizes = [t.numel() for t in all_gather_inputs]
            all_gather_input_numel = sum(inp_split_sizes)
        all_gather_output = all_gather_comm.allocate(
            (all_gather_input_numel * world_size,), dtype=dtype, device=device
        )
        if flat_buffer_ready:
            all_gather_inputs = list(torch.split(param_group._flat_param_buffer, inp_split_sizes))
            all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
                all_gather_inputs,
                all_gather_output,
                inp_split_sizes,
                all_gather_input_numel,
                rank,
            )
            del all_gather_inputs
        else:
            all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
                all_gather_inputs,
                all_gather_output,
                inp_split_sizes,
                all_gather_input_numel,
                rank,
            )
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
        return _fsdp_collectives.AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            inp_split_sizes,
        )


@torch.no_grad()
def _patched_foreach_all_gather2(
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    async_op: bool,
    all_gather_copy_in_stream: torch.Stream,
    all_gather_stream: torch.Stream,
    device: torch.device,
    all_gather_comm,
):
    world_size, rank = group.size(), group.rank()
    device_handle = _fsdp_collectives._get_device_handle(device.type)
    with device_handle.stream(all_gather_copy_in_stream):
        param_group = _get_flat_owner(fsdp_params)
        flat_buffer_ready, _ = _ensure_flat_buffer(param_group)
        if flat_buffer_ready:
            if param_group is None or param_group._flat_param_buffer is None:
                raise AssertionError("Expected flat buffer owner and buffer for flat all-gather")
            if param_group._flat_ready_event is not None:
                all_gather_copy_in_stream.wait_event(param_group._flat_ready_event)
                param_group._flat_ready_event = None
            (
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                dtype,
                inp_split_sizes,
                all_gather_input_numel,
            ) = _get_flat_all_gather_metadata(param_group)
        else:
            param_all_gather_inputs = _fsdp_collectives._get_param_all_gather_inputs(fsdp_params)
            (
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                dtype,
            ) = _fsdp_collectives._get_all_gather_input_metadatas(param_all_gather_inputs)
            if dtype == torch.uint8:
                all_gather_inputs = [
                    t.view(torch.uint8) for ts in param_all_gather_inputs for t in ts
                ]
            else:
                all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
            inp_split_sizes = [t.numel() for t in all_gather_inputs]
            all_gather_input_numel = sum(inp_split_sizes)
        all_gather_output = all_gather_comm.allocate(
            (all_gather_input_numel * world_size,), dtype=dtype, device=device
        )
        if flat_buffer_ready:
            all_gather_input = all_gather_output.narrow(
                0, all_gather_input_numel * rank, all_gather_input_numel
            )
            all_gather_input.copy_(param_group._flat_param_buffer, non_blocking=True)
        else:
            all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
                all_gather_inputs,
                all_gather_output,
                inp_split_sizes,
                all_gather_input_numel,
                rank,
            )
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
        return _fsdp_collectives.AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            inp_split_sizes,
        )


@torch.no_grad()
def _patched_foreach_all_gather3(
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    async_op: bool,
    all_gather_copy_in_stream: torch.Stream,
    all_gather_stream: torch.Stream,
    device: torch.device,
    all_gather_comm,
):
    world_size, rank = group.size(), group.rank()
    device_handle = _fsdp_collectives._get_device_handle(device.type)
    with device_handle.stream(all_gather_copy_in_stream):
        param_group = _get_flat_owner(fsdp_params)
        flat_buffer_ready, _ = _ensure_flat_buffer(param_group)
        if flat_buffer_ready:
            if param_group is None or param_group._flat_param_buffer is None:
                raise AssertionError("Expected flat buffer owner and buffer for flat all-gather")
            if param_group._flat_ready_event is not None:
                all_gather_copy_in_stream.wait_event(param_group._flat_ready_event)
                param_group._flat_ready_event = None
            (
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                dtype,
                inp_split_sizes,
                all_gather_input_numel,
            ) = _get_flat_all_gather_metadata(param_group)
        else:
            param_all_gather_inputs = _fsdp_collectives._get_param_all_gather_inputs(fsdp_params)
            (
                param_all_gather_input_dtypes,
                param_all_gather_input_numels,
                dtype,
            ) = _fsdp_collectives._get_all_gather_input_metadatas(param_all_gather_inputs)
            if dtype == torch.uint8:
                all_gather_inputs = [
                    t.view(torch.uint8) for ts in param_all_gather_inputs for t in ts
                ]
            else:
                all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
            inp_split_sizes = [t.numel() for t in all_gather_inputs]
            all_gather_input_numel = sum(inp_split_sizes)
        all_gather_output = all_gather_comm.allocate(
            (all_gather_input_numel * world_size,), dtype=dtype, device=device
        )
        if flat_buffer_ready:
            all_gather_input = _get_flat_direct_input(param_group, dtype)
        else:
            all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
                all_gather_inputs,
                all_gather_output,
                inp_split_sizes,
                all_gather_input_numel,
                rank,
            )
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
        return _fsdp_collectives.AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            inp_split_sizes,
        )


def _patched_all_gather_allocate(
    self,
    size: Sequence[Union[int, torch.SymInt]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if getattr(self, "_use_mem_cache", False):
        return _fsdp_mem_cache.allocate(size, dtype=dtype, device=device)
    return torch.empty(*size, dtype=dtype, device=device)


def _patched_wait_all_gather_streams_on_event(original_func):
    def wrapper(self, event: Optional[torch.Event]):
        original_func(self, event)
        # if previous layer deferred free for overlap, free its output in current comm_ctx.all_gather_state
        if self._training_state == TrainingState.FORWARD and self.comm_ctx.all_gather_state:
            prev_all_gather_output = self.comm_ctx.all_gather_state.all_gather_result.all_gather_output
            _fsdp_mem_cache.free(prev_all_gather_output)
        # if current layer no need to defer free, free output after all_gather_copy_out event
        elif self._all_gather_result:
            all_gather_output = self._all_gather_result.all_gather_output
            _fsdp_mem_cache.free(all_gather_output)
    return wrapper


def _patched_reduce_scatter_allocate(
    self,
    size: Sequence[Union[int, torch.SymInt]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    # foreach_reduce allocates memory for both input and output, we only cache the input, i.e. on the first call
    if getattr(self, "_use_mem_cache", False) and not getattr(self, "_mem_cache_flag", False):
        self._mem_cache_flag = True
        return _fsdp_mem_cache.allocate(size, dtype=dtype, device=device)
    return torch.empty(*size, dtype=dtype, device=device)


def _patched_foreach_reduce(original_foreach_reduce):
    def wrapper(*args, **kwargs):
        out = original_foreach_reduce(*args, **kwargs)
        # free memory cache for reduce-scatter input
        _fsdp_mem_cache.free(out[0])
        reduce_scatter_comm = kwargs.get("reduce_scatter_comm", args[4])
        reduce_scatter_comm._mem_cache_flag = False
        return out
    return wrapper


def _patched_post_forward(original_post_forward):
    # if _skip_post_forward is True, return output directly and skip the original post_forward
    # if False, run original post_forward and then set _skip_post_forward to True
    def wrapper(self, module, args, out):
        if getattr(self, "_skip_post_forward", False):
            return out
        out = original_post_forward(self, module, args, out)
        self._skip_post_forward = True
        return out
    return wrapper


def _patched_post_backward(original_post_backward):
    # reset _skip_post_forward to False before running original post_backward
    def wrapper(self):
        self._skip_post_forward = False
        original_post_backward(self)
    return wrapper


def move_attr(src_obj, src_attr, dst_obj, dst_attr):
    # move value of src_attr from src_obj to dst_attr of dst_obj, and clear src_attr of src_obj
    src_value = getattr(src_obj, src_attr, None)
    setattr(dst_obj, dst_attr, src_value)
    if type(src_value) in (list, tuple, set, dict):
        setattr(src_obj, src_attr, type(src_value)()) # [] / () / set() / {}
    else:
        setattr(src_obj, src_attr, None)


def _patched_fsdp_state_post_forward(original_post_forward):
    # manage forward prefetch state backup/restoration based on training state
    # skip custom logic if skip flag is set or training state is PRE_BACKWARD
    def wrapper(self, module, args, out):
        if not hasattr(self, "_backup_forward_fetch"):
            self._backup_forward_fetch = None

        if hasattr(module, "skip_custom_post_forward") or not self._fsdp_param_group:
            return original_post_forward(self, module, args, out)

        # restore backup state if _skip_post_forward is True or in PRE_BACKWARD state
        skip_post_forward = getattr(self._fsdp_param_group, "_skip_post_forward", False)
        if skip_post_forward or self._training_state == TrainingState.PRE_BACKWARD:
            if self._backup_forward_fetch is not None:
                move_attr(self, "_backup_forward_fetch", self, "_states_to_forward_prefetch")
            return original_post_forward(self, module, args, out)

        # backup forward prefetch state before original post_forward
        move_attr(self, "_states_to_forward_prefetch", self, "_backup_forward_fetch")
        return original_post_forward(self, module, args, out)
    return wrapper


def _apply_fsdp_patch():
    # essential patch to run on NPU
    FSDPParamGroup.finalize_backward = _patched_finalize_backward
    _fsdp_collectives._get_param_all_gather_inputs = _patched_get_param_all_gather_inputs
    torch.ops.fsdp.all_gather_copy_in = _patched_all_gather_copy_in
    torch.ops.fsdp.all_gather_copy_in.default = _patched_all_gather_copy_in


def _apply_fsdp_enhance_patch():
    global _FSDP_ENHANCE_PATCH_APPLIED
    if _FSDP_ENHANCE_PATCH_APPLIED:
        return

    # support using memory cache for FSDP comm ops
    FSDPParamGroup.__init__ = _patched_fsdp_param_group_init(FSDPParamGroup.__init__)
    FSDPParamGroup.lazy_init = _patched_fsdp_param_group_lazy_init(FSDPParamGroup.lazy_init)
    FSDPParam.reset_sharded_param = _patched_reset_sharded_param(FSDPParam.reset_sharded_param)
    FSDPParamGroup._wait_all_gather_streams_on_event \
        = _patched_wait_all_gather_streams_on_event(FSDPParamGroup._wait_all_gather_streams_on_event)
    _fsdp_collectives.DefaultAllGather.allocate = _patched_all_gather_allocate
    _fsdp_collectives.DefaultReduceScatter.allocate = _patched_reduce_scatter_allocate
    origin_foreach_reduce = _fsdp_collectives.foreach_reduce
    _fsdp_collectives.foreach_reduce = _patched_foreach_reduce(origin_foreach_reduce)
    # Switch to _patched_foreach_all_gather1/2/3 here when benchmarking.
    _fsdp_collectives.foreach_all_gather = _patched_foreach_all_gather2
    # _fsdp_param_group imported these functions before patching
    _fsdp_param_group.DefaultAllGather.allocate = _patched_all_gather_allocate
    _fsdp_param_group.DefaultReduceScatter.allocate = _patched_reduce_scatter_allocate
    _fsdp_param_group.foreach_reduce = _patched_foreach_reduce(origin_foreach_reduce)
    _fsdp_param_group.foreach_all_gather = _patched_foreach_all_gather2


    # optimize communication, e.g. removing redundant all-gather when recomputing in backward
    FSDPState._post_forward = _patched_fsdp_state_post_forward(FSDPState._post_forward)
    FSDPParamGroup.post_forward = _patched_post_forward(FSDPParamGroup.post_forward)
    FSDPParamGroup.post_backward = _patched_post_backward(FSDPParamGroup.post_backward)

    _FSDP_ENHANCE_PATCH_APPLIED = True


def _get_flat_flag_modules(modules):
    if isinstance(modules, list):
        return modules
    return [modules]


def fully_shard(*args, **kwargs):
    _apply_fsdp_enhance_patch()
    if not args:
        return torch_fully_shard(*args, **kwargs)
    module_restore_infos = []
    for module in _get_flat_flag_modules(args[0]):
        had_attr = hasattr(module, "_use_flat_param_buffer")
        old_value = getattr(module, "_use_flat_param_buffer", None)
        module_restore_infos.append((module, had_attr, old_value))
        module._use_flat_param_buffer = True
    try:
        return torch_fully_shard(*args, **kwargs)
    finally:
        for module, had_attr, old_value in module_restore_infos:
            if had_attr:
                module._use_flat_param_buffer = old_value
            elif hasattr(module, "_use_flat_param_buffer"):
                delattr(module, "_use_flat_param_buffer")


fully_shard.state = torch_fully_shard.state
fully_shard.__doc__ = torch_fully_shard.__doc__

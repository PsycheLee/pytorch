from functools import wraps
import torch
import torch_npu
import torch.distributed.launcher.api
import torch.distributed.nn.functional

from torch.distributed.fsdp import sharded_grad_scaler
from torch_npu.npu.amp.sharded_grad_scaler import _ShardedGradScaler

from torch_npu.utils.utils import _apply_npu_show_warning
from torch_npu.utils.storage import _add_storage_methods
from torch_npu.utils.dlpack import _apply_dlpack_patch
from torch_npu.utils._module import _apply_module_patch
from torch_npu.utils.tensor_methods import _add_tensor_methods
from torch_npu.utils.serialization import _add_serialization_methods
from torch_npu.utils.npu_intercept import _add_intercept_methods
from torch_npu.utils.collect_env import _add_collect_env_methods
from torch_npu.utils._dynamo import add_dynamo_methods
from torch_npu.utils._optim import add_optim_method
from torch_npu.utils._step import add_perf_dump_patch
from torch_npu.utils._graph_tree import _apply_npugraph_tree_methods
from torch_npu.utils._npu_meta_registration import npu_patch_meta

from torch_npu.npu._format import _apply_npu_format_patch
from torch_npu.profiler._add_mstx_patch import _apply_mstx_patch
from torch_npu.distributed.fsdp._add_fsdp_patch import _apply_fsdp_patch
from torch_npu.multiprocessing.reductions import _add_reductions_methods


def _wrap_torch_patch_warning_func(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        warnings.warn(_warn_msg[func.__name__])
        return func(*args, **kwargs)
    return wrapper


def apply_warning_patches():
    _warn_msg = {
        "DropoutWithByteMask": (
            "torch.nn.DropoutWithByteMask is deprecated and will be removed in future version. "
            "Use torch_npu.contrib.module.DropoutWithByteMask instead."
        ),
        "dropout_with_byte_mask": (
            "torch.nn.functional.dropout_with_byte_mask is deprecated and will be removed in future version. "
            "Use torch_npu.contrib.function.dropout_with_byte_mask instead."
        ),
    }

    setattr(torch.nn, "DropoutWithByteMask", _wrap_torch_patch_warning_func(torch.nn.DropoutWithByteMask))
    setattr(torch.nn.functional, "dropout_with_byte_mask", _wrap_torch_patch_warning_func(torch.nn.functional.dropout_with_byte_mask))


def _apply_sharded_grad_scaler_patch():
    torch.distributed.fsdp.sharded_grad_scaler.ShardedGradScaler = _ShardedGradScaler


def apply_class_patches():
    _apply_npu_show_warning()
    _add_storage_methods()
    _apply_dlpack_patch()
    _apply_module_patch()
    _add_tensor_methods()
    _add_serialization_methods()
    _add_intercept_methods()
    _add_collect_env_methods()
    add_dynamo_methods()
    add_optim_method()
    _apply_sharded_grad_scaler_patch()
    add_perf_dump_patch()
    apply_distributed_methods_patch()
    _apply_mstx_patch()
    _add_reductions_methods()
    _apply_npu_format_patch()
    _apply_fsdp_patch()
    _apply_npugraph_tree_methods()
    npu_patch_meta()
    apply_warning_patches()


def apply_distributed_methods_patch():
    torch._C._distributed_c10d._verify_params_across_processes = torch_npu.distributed._verify_params_across_processes
    torch.distributed.batch_isend_irecv = torch_npu.distributed.distributed_c10d._batch_isend_irecv
    torch.distributed.distributed_c10d.batch_isend_irecv = torch_npu.distributed.distributed_c10d._batch_isend_irecv
    torch.distributed.gather = torch_npu.distributed.distributed_c10d._gather
    torch.distributed.distributed_c10d.gather = torch_npu.distributed.distributed_c10d._gather
    torch.distributed.gather_object = torch_npu.distributed.distributed_c10d._gather_object
    torch.distributed.distributed_c10d.gather_object = torch_npu.distributed.distributed_c10d._gather_object
    torch.distributed.is_hccl_available = torch_npu.distributed.is_hccl_available
    torch.distributed.reinit_process_group = torch_npu.distributed.reinit_process_group
    torch.distributed.distributed_c10d.rendezvous = torch_npu.distributed.distributed_c10d._trigger_rendezvous_decorator(torch.distributed.distributed_c10d.rendezvous)
    torch.distributed.launcher.api._get_addr_and_port = torch_npu.distributed.distributed_c10d._trigger__get_addr_and_port_decorator(torch.distributed.launcher.api._get_addr_and_port)
    torch._C._distributed_c10d.ProcessGroup._get_sequence_number_for_group = (
        torch_npu.distributed.distributed_c10d._hccl_get_sequence_number_for_group)
    torch.distributed.nn.functional._AllGatherBase.backward = torch_npu.distributed.nn.functional._allgather_base_backward_hccl
    torch.distributed.distributed_c10d._add_ephemeral_timeout_for_all_pgs = torch_npu.distributed.distributed_c10d._hccl_add_ephemeral_timeout_for_all_pgs
from typing import Dict,Any
import hashlib
import functools
import json

import torch
from torch._inductor.codecache import CacheBase
from torch.distributed import distributed_c10d
from torch.distributed.distributed_c10d import (
    _world,
    timedelta,
)
from torch._inductor import compile_fx
from torch.library import Library, impl
from ..npu.utils import get_anir_mode

python_dispatcher_lib = Library("aten", "IMPL", "PythonDispatcher")

@impl(python_dispatcher_lib, "embedding_backward")
def embedding_backward(grad, indices, num_weights, padding_idx, scale_grad_by_freq, sparse):
    if sparse != False:
        raise RuntimeError("the current NPU does not yet support sparse tensor, when sparse is set to True")
    return torch.ops.aten.embedding_dense_backward(grad, indices,  num_weights, padding_idx, scale_grad_by_freq)

@impl(python_dispatcher_lib, "contiguous")
def py_contiguous(x, memory_format=torch.contiguous_format):
    return x.clone(memory_format=memory_format)


@staticmethod
@functools.lru_cache(None)
def _patch_get_system() -> Dict[str, Any]:
    system = {}
    system["hash"] = hashlib.sha256(
        json.dumps(system, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return system


def _patch_add_ephemeral_timeout_for_all_pgs(timeout: timedelta) -> None:
    """
    This API adds an ephemeral timeout extension for all PGs locally
    on one rank. The timeout gets reset when the first collective issued
    after API called finished.
    NOTE: We only support to set timeout for cuda backends for now.
    NOTE: While this feature
    provides flexibility in specific scenarios, it introduces statefulness
    to timeout setting. Therefore, it is advisable to use this API sparingly
    and consider alternative approaches, such as directly setting the timeout
    or utilizing a barrier collective (one can set any timeout to the barrier),
    whenever feasible.

    Args:
        timeout (timedelta): The delta of timeout to extend.

    Returns:
        None.
    """
    for pg in _world.pg_map.keys():
        devices = pg._device_types
        if torch.device("npu") in devices:
            backend = pg._get_backend(torch.device("npu"))
                
CacheBase.get_system = _patch_get_system
distributed_c10d._add_ephemeral_timeout_for_all_pgs = _patch_add_ephemeral_timeout_for_all_pgs

if get_anir_mode() == 'O0':
    @torch.ops.aten.silu_backward.default.py_impl(torch._C.DispatchKey.CompositeImplicitAutograd)
    def my_silu_backward(grad_out, self):
        # use with some caution: this is only really valid to run in the context of proxy tensor tracing
        return NotImplemented
    
    
@impl(python_dispatcher_lib, "matmul_backward")
def matmul_backward_decomposition(grad, self, other, mask):
    dim_self = self.dim()
    dim_other = other.dim()

    size_grad = grad.size()
    size_self = self.size()
    size_other = other.size()
    grad_self = None
    grad_other = None
    
    def matmul_backward_1d_1d():
        nonlocal grad_self, grad_other
        grad_self = other.mul(grad) if mask[0] else grad_self
        grad_other = self.mul(grad) if mask[1] else grad_other
        return grad_self, grad_other
    
    def matmul_backward_2d_1d():
        nonlocal grad_self, grad_other
        grad_self = grad.unsqueeze(1).mm(other.unsqueeze(0)) if mask[0] else grad_self
        grad_other = self.transpose(-1, -2).mm(grad.unsqueeze(1)).squeeze_(1) if mask[1] else grad_other
        return grad_self, grad_other
    
    def matmul_backward_1d_2d():
        nonlocal grad_self, grad_other
        grad_self = grad.unsqueeze(0).mm(other.transpose(-1, -2)).squeeze_(0) if mask[0] else grad_self
        grad_other = self.unsqueeze(1).mm(grad.unsqueeze(0)) if mask[1] else grad_other
        return grad_self, grad_other
    
    def matmul_backward_nd_lt3d():
        nonlocal grad_self, grad_other
        view_size = 1 if dim_other == 1 else size_grad[-1]
        unfolded_grad = (grad.unsqueeze(-1) if dim_other == 1 else grad).contiguous().view(-1, view_size)
        if mask[0]:
            unfolded_other = other.unsqueeze(0) if dim_other == 1 else other.transpose(-1, -2)
            grad_self = unfolded_grad.mm(unfolded_other).view(size_self)

        if mask[1]:
            # create a 2D-matrix from self
            unfolded_self = self.contiguous().view(-1, size_self[-1])
            grad_other = unfolded_self.transpose(-1, -2).mm(unfolded_grad).view(size_other)
        return grad_self, grad_other
    
    def matmul_backward_lt3d_nd():
        nonlocal grad_self, grad_other
        view_size = 1 if dim_self == 1 else size_grad[-2]
        unfolded_grad_t = grad.view(-1, view_size) if dim_self == 1 else \
                                                        grad.transpose(-1, -2).contiguous().view(-1, view_size)
        if mask[0]:
            # create a 2D-matrix from other
            unfolded_other_t = \
                other.transpose(-1, -2).contiguous().view(-1, size_other[-2]).transpose(-1, -2)
            grad_self = unfolded_other_t.mm(unfolded_grad_t).transpose(-1, -2).view(size_self)

        if mask[1]:
            size_other_t = list(size_other[:-2])
            size_other_t.extend([size_other[dim_other - 1], size_other[dim_other - 2]])
            unfolded_self = self.unsqueeze(0) if dim_self == 1 else self
            grad_other = unfolded_grad_t.mm(unfolded_self).view(size_other_t).transpose(-1, -2)
        return grad_self, grad_other
            
    if dim_self == 1 and dim_other == 1:
        grad_self, grad_other = matmul_backward_1d_1d()
    elif dim_self == 2 and dim_other == 1:
        grad_self, grad_other = matmul_backward_2d_1d()
    elif dim_self == 1 and dim_other == 2:
        grad_self, grad_other = matmul_backward_1d_2d()
    elif dim_self >= 3 and (dim_other == 1 or dim_other == 2):
        # create a 2D-matrix from grad
        grad_self, grad_other = matmul_backward_nd_lt3d()
    elif (dim_self == 1 or dim_self == 2) and dim_other >= 3:
        # create a 2D-matrix from grad
        grad_self, grad_other = matmul_backward_lt3d_nd()
    else:
        grad_self = torch.matmul(grad, other.transpose(-1, -2)) if mask[0] else grad_self
        grad_other = torch.matmul(self.transpose(-1, -2), grad) if mask[1] else grad_other

    return grad_self, grad_other
    

# disable some passes
def _empty_recursive_pre_grad_passes(gm, example_inputs):
    return gm


# disable some passes
def _empty_recursive_joint_graph_passes(gm):
    return gm


# disable some passes
def _empty_recursive_post_grad_passes(gm, is_inference: bool = False):
    return gm


compile_fx._recursive_pre_grad_passes = _empty_recursive_pre_grad_passes
compile_fx._recursive_joint_graph_passes = _empty_recursive_joint_graph_passes
compile_fx._recursive_post_grad_passes = _empty_recursive_post_grad_passes
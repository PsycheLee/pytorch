from functools import wraps, reduce, lru_cache
from typing import Callable, Optional, Tuple
import torch
from torch import Tensor
from torch._subclasses import fake_tensor as _subclasses_fake_tensor
import torch._prims_common as utils

aten = torch.ops.aten


def _unsqueeze_to_dim(x: Tensor, dim: int) -> Tensor:
    for _ in range(dim - x.dim()):
        x = x.unsqueeze(-1)
    return x


def native_batch_norm_helper_new(
    batch_input: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    running_mean: Optional[Tensor],
    running_var: Optional[Tensor],
    training: bool,
    momentum: float,
    eps: float,
    functional: bool,
) -> tuple[Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:

    reduction_dims = [0] + list(range(2, batch_input.dim()))
    computation_dtype = utils.get_computation_dtype(batch_input.dtype)
    new_running_mean = running_mean
    new_running_var = running_var
    if training:
        computation_dtype = utils.get_computation_dtype(batch_input.dtype)
        input_acc = batch_input.to(dtype=computation_dtype)
        biased_var, mean = torch.var_mean(
            input_acc, dim=reduction_dims, correction=0, keepdim=True
        )
        rstd = torch.rsqrt(biased_var + eps)

        output = (batch_input - mean) * rstd

        save_mean = torch.squeeze(mean, reduction_dims)
        save_rstd = torch.squeeze(rstd, reduction_dims)
        if running_mean is not None:
            new_running_mean = momentum * save_mean + (1 - momentum) * running_mean
            if not functional:
                running_mean.copy_(new_running_mean)
        if running_var is not None:
            n = batch_input.numel() / batch_input.shape[1]
            # This doesn't strictly match eager's numerics, which accumulates var sum and then directly applies the correction
            # But... that would require re-implementing var here, for negligible numerics gain on a tensor whose
            # numerics probably don't matter.
            squeezed_var = torch.squeeze(biased_var, reduction_dims)
            unbiased_var = squeezed_var * (n / (n - 1))
            new_running_var = momentum * unbiased_var + (1 - momentum) * running_var
            if not functional:
                running_var.copy_(new_running_var)
    else:
        running_mean = running_mean.to(dtype=computation_dtype, copy=True)
        new_running_mean = running_mean
        running_var = running_var.to(dtype=computation_dtype, copy=True)
        new_running_var = running_var
        mean = running_mean
        invstd = 1 / (torch.sqrt(running_var + eps))
        # Very annoying inconsistency where CPU and CUDA give different shapes
        if batch_input.device.type != "cpu":
            save_mean = running_mean
            save_rstd = invstd
            
        if batch_input.device.type == "npu":
            save_mean = batch_input.new_zeros((0,))
            save_rstd = batch_input.new_zeros((0,))
            
        else:
            save_mean = batch_input.new_zeros((0,))
            save_rstd = batch_input.new_zeros((0,))
        mean = _unsqueeze_to_dim(mean, batch_input.dim() - 1)
        invstd = _unsqueeze_to_dim(invstd, batch_input.dim() - 1)
        output = (batch_input - mean) * invstd

    if weight is not None:
        weight = weight.flatten()
        weight = _unsqueeze_to_dim(weight, batch_input.dim() - 1)
        output = output * weight

    if bias is not None:
        bias = bias.flatten()
        bias = _unsqueeze_to_dim(bias, batch_input.dim() - 1)
        output = output + bias

    if batch_input.device.type == "cpu" or batch_input.device.type == "npu":
        save_mean = save_mean.to(dtype=batch_input.dtype)
        save_rstd = save_rstd.to(dtype=batch_input.dtype)
    return (
        output.to(dtype=batch_input.dtype),
        save_mean,
        save_rstd,
        new_running_mean,
        new_running_var,
    )


def npu_patch_meta():
    
    torch._decomp.decompositions.native_batch_norm_helper = native_batch_norm_helper_new


    
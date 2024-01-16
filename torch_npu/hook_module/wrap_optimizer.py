import os
import torch
import torch_npu
from torch_npu.utils.silent_error import silent_fault_check, is_hookmodule_list_empty

torch_optim_list = [
    torch.optim.Adadelta,
    torch.optim.Adagrad,
    torch.optim.Adam,
    torch.optim.AdamW,
    torch.optim.SparseAdam,
    torch.optim.Adamax,
    torch.optim.ASGD,
    torch.optim.SGD,
    torch.optim.RAdam,
    torch.optim.Rprop,
    torch.optim.RMSprop,
    torch.optim.NAdam,
    torch.optim.LBFGS
]

torch_npu_optim_list = [
    torch_npu.optim.NpuFusedOptimizerBase,
    torch_npu.optim.NpuFusedSGD,
    torch_npu.optim.NpuFusedAdadelta,
    torch_npu.optim.NpuFusedLamb,
    torch_npu.optim.NpuFusedAdam,
    torch_npu.optim.NpuFusedAdamW,
    torch_npu.optim.NpuFusedAdamP,
    torch_npu.optim.NpuFusedBertAdam,
    torch_npu.optim.NpuFusedRMSprop,
    torch_npu.optim.NpuFusedRMSpropTF
]


def wrap_step(func):
    def wrapper(*args, **kwargs):
        if (is_hookmodule_list_empty):
            return func(*args, **kwargs)
        found_silent_flag = False
        is_check_error = silent_fault_check()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            silent_tensor = torch.tensor(is_check_error, dtype=torch.float32).npu()
            torch.distributed.all_reduce(silent_tensor, torch.distributed.ReduceOp.MAX)
            found_silent_flag = (silent_tensor.item() > 0)
        else:
            found_silent_flag = is_check_error
        if found_silent_flag and int(os.getenv("NPU_RECOVERY", "0")):
            torch_npu.npu.print_error_plog("NPUCheckEvent:AICore Numerical error happen, skip this step!")
            return None

        return func(*args, **kwargs)
    return wrapper


def wrap_optimizer():
    optim_list = torch_optim_list + torch_npu_optim_list
    for optim in optim_list:
        optim.step = wrap_step(optim.step)


import torch
import torch.distributed as dist
import torch_npu


def create_process(store, group_rank, group_size, timeout):
        return torch_npu._C._distributed_c10d.ProcessGroupHCCL(store, group_rank, group_size, timeout)

def init_npu():
    dist.Backend.register_backend("hccl", create_process)

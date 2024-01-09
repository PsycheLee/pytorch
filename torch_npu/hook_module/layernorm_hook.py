import torch
import torch_npu

def hook(*args, **kwargs):
    gamma = torch.max(args[1][1])
    layernorm_list.append(gamma)
    return

def layernorm_hook(temp_list):
    global layernorm_list
    layernorm_list = temp_list
    return hook
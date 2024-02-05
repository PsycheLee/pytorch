import torch
import torch_npu

def hook(*args, **kwargs):
    w_g = torch.max(args[1][1])
    linear_list.append(w_g)
    return

def linear_hook(temp_list):
    global linear_list
    linear_list = temp_list
    return hook
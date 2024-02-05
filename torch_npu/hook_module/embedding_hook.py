import torch
import torch_npu

def hook(*args, **kwargs):
    w_g = torch.max(args[1][1])
    embedding_list.append(w_g)
    return

def embedding_hook(temp_list):
    global embedding_list
    embedding_list = temp_list
    return hook
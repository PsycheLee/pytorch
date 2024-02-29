import os
import time
import torch
from torch.nn.functional import layer_norm as origin_layernorm
from torch.nn.functional import embedding as origin_embedding

import torch_npu
from .SilentFaultDetectionAlgorithm import SilentFaultDetectionAlgorithm


class HOOKModule:
    sfda = SilentFaultDetectionAlgorithm()
    global_step = 0
    collect_flag = False
    silent_check_result = False
    embedding_list = []
    layernorm_list = []
    sfda_stream = None
    
    @classmethod
    def hook_embedding(cls, grad):
        if not cls.collect_flag:
            return
        if (grad.dtype == torch.float16):
            grad = grad.float()
        cls.embedding_list.append([torch.norm(grad), time.time()])
        return
    
    @classmethod
    def hook_layernorm(cls, grad):
        if not cls.collect_flag:
            return
        if (grad.dtype == torch.float16):
            grad = grad.float()
        cls.layernorm_list.append([torch.norm(grad), time.time()])
        return

    @staticmethod
    def custom_layernorm(input_layernorm, normalized_shape, weight, bias, eps):
        if weight is not None and weight.requires_grad and weight._backward_hooks is None:
            weight.register_hook(HOOKModule.hook_layernorm)
        return origin_layernorm(input_layernorm, normalized_shape, weight, bias, eps)

    @staticmethod
    def custom_embedding(input_embedding, weight, padding_idx, max_norm,
                norm_type, scale_grad_by_freq, sparse):
        if weight is not None and weight.requires_grad and weight._backward_hooks is None:
            weight.register_hook(HOOKModule.hook_embedding)
        return origin_embedding(input_embedding, weight, padding_idx, max_norm,
                norm_type, scale_grad_by_freq, sparse)


def functional_patch():
    torch.nn.functional.layer_norm = HOOKModule.custom_layernorm
    torch.nn.functional.embedding = HOOKModule.custom_embedding

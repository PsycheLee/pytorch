import os
import torch
from torch.nn.functional import linear as origin_linear
from torch.nn.functional import layer_norm as origin_layernorm
from torch.nn.functional import embedding as origin_embedding
from .SilentFaultDetectionAlgorithm import SilentFaultDetectionAlgorithm


class HOOKModule:
    sfda = SilentFaultDetectionAlgorithm()
    global_step = 0
    linear_list = []
    embedding_list = []
    layernorm_list = []
    
    def hook_linear(grad):
        HOOKModule.linear_list.append(torch.norm(grad))
        return

    def hook_embedding(grad):
        HOOKModule.embedding_list.append(torch.norm(grad))
        return

    def hook_layernorm(grad):
        HOOKModule.layernorm_list.append(torch.norm(grad))
        return

    def custom_linear(input_linear, weight, bias):
        if weight is not None and weight.requires_grad and weight._backward_hooks is None:
            weight.register_hook(HOOKModule.hook_linear)
        return origin_linear(input_linear, weight, bias)

    def custom_layernorm(input_layernorm, normalized_shape, weight, bias, eps):
        if weight is not None and weight.requires_grad and weight._backward_hooks is None:
            weight.register_hook(HOOKModule.hook_layernorm)
        return origin_layernorm(input_layernorm, normalized_shape, weight, bias, eps)

    def custom_embedding(input_embedding, weight, padding_idx, max_norm,
                norm_type, scale_grad_by_freq, sparse):
        if weight is not None and weight.requires_grad and weight._backward_hooks is None:
            weight.register_hook(HOOKModule.hook_embedding)
        return origin_embedding(input_embedding, weight, padding_idx, max_norm,
                norm_type, scale_grad_by_freq, sparse)


def functional_patch():
    torch.nn.functional.linear = HOOKModule.custom_linear
    torch.nn.functional.layer_norm = HOOKModule.custom_layernorm
    torch.nn.functional.embedding = HOOKModule.custom_embedding

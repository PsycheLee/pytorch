import os
import time
import torch
from torch.nn.functional import layer_norm as origin_layernorm
from torch.nn.functional import embedding as origin_embedding

import torch_npu
from .SilentFaultDetectionAlgorithm import SilentFaultDetectionAlgorithm


class HOOKModule:
    indicator_dict = dict()
    layer_number = 0
    scale_loss = 1.0
    global_step = 0
    min_step = 7

    @classmethod
    def init_silent_fault_check(cls, scale_loss):
        cls.scale_loss = scale_loss
        cls.layer_number = 0
        cls.global_step += 1

    @classmethod
    def silent_fault_check(cls, grad):
        if (grad.dtype == torch.float16):
            grad = grad.float()
        val = torch.norm(grad)
        if cls.layer_number not in cls.indicator_dict:
            cls.indicator_dict[cls.layer_number] = SilentFaultDetectionAlgorithm()
        sfda = cls.indicator_dict[cls.layer_number]
        global_step = torch.tensor(cls.global_step).npu()
        ret = torch_npu.npu_silent_check(grad * cls.scale_loss, val, sfda.pre_val, sfda.min_val, sfda.max_val, global_step, cls.min_step, sfda.upper_thresh[0], sfda.sigma_thresh[0], sfda.upper_thresh[1], sfda.sigma_thresh[1]) # 算法需要对pre_val做修改更新
        cls.layer_number += 1
        return ret
        
    @classmethod
    def check_hook(cls, grad):
        cls.silent_fault_check(grad)
        return

    @staticmethod
    def custom_layernorm(input_layernorm, normalized_shape, weight, bias, eps):
        if input_layernorm is not None and input_layernorm.requires_grad and input_layernorm._backward_hooks is None:
            input_layernorm.register_hook(HOOKModule.check_hook)
        return origin_layernorm(input_layernorm, normalized_shape, weight, bias, eps)

    @staticmethod
    def custom_embedding(input_embedding, weight, padding_idx, max_norm,
                norm_type, scale_grad_by_freq, sparse):
        if weight is not None and weight.requires_grad and weight._backward_hooks is None:
            weight.register_hook(HOOKModule.check_hook)
        return origin_embedding(input_embedding, weight, padding_idx, max_norm,
                norm_type, scale_grad_by_freq, sparse)


def functional_patch():
    torch.nn.functional.layer_norm = HOOKModule.custom_layernorm
    torch.nn.functional.embedding = HOOKModule.custom_embedding

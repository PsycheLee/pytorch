import torch
from torch._inductor import config
from . import pre_custom_passes


def pre_grad_custom_pass_fuc():
    config.pre_grad_custom_pass = pre_custom_passes.run_register_pre_custom_passes
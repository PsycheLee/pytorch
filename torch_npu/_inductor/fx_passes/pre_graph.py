import torch
from torch._inductor import config
from . import pre_custom_passes, post_grad_custom_passes


def pre_grad_custom_pass_fuc():
    config.pre_grad_custom_pass = pre_custom_passes.run_register_pre_custom_passes


def post_grad_custom_pass_fuc():
    config.post_grad_custom_post_pass = post_grad_custom_passes.run_post_grad_custom_post_pass
import torch
from torch._inductor import config
from . import post_custom_passes


def post_grad_custom_pass_fuc():
    config.post_grad_custom_post_pass = post_custom_passes.run_register_post_custom_passes
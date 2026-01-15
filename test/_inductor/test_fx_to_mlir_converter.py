#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
Test PyTorch FX to Torch MLIR converter.
"""

import torch
import torch.nn as nn


def create_simple_model() -> nn.Module:
    class SimpleConvNet(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            x.add_(1)
            return x

    return SimpleConvNet()


def compile_net():
    from torch._inductor import config as inductor_config
    from torch_npu._inductor.fx_to_mlir_converter import _fx_to_mlir_converter
    inductor_config.post_grad_custom_post_pass = _fx_to_mlir_converter
    model = create_simple_model()
    test_input = torch.randn(2, 3, 32, 32)
    compiled_model = torch.compile(
        model,
        backend="inductor",
        dynamic=False
    )
    compiled_model(test_input)


if __name__ == "__main__":
    compile_net()

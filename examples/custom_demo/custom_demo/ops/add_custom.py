import torch
from torch.autograd import Function
from torch.nn import Module

import torch_npu
import custom_c


class AddFunction(Function):
    @staticmethod
    def forward(ctx, input1, input2):
        result = custom_c.add_custom(input1, input2)
        return result

add_custom = AddFunction.apply
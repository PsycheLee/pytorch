# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch_npu
from torch import Tensor
from torch.nn.common_types import _size_2_t
from torch.nn.parameter import Parameter
from torch.nn.modules.utils import _pair

OUTPUT_DTYPE_STR_TO_INT = {
    "float16": 0
}

UNKNOWN_OUTPUT_DTYPE = -1


class QuantConv2d(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: _size_2_t,
                 output_dtype: str,
                 stride: _size_2_t = 1,
                 padding: _size_2_t = 0,
                 dilation: _size_2_t = 1,
                 groups: int = 1,
                 bias: bool = True,
                 offset: bool = False,
                 offset_x: int = 0,
                 round_mode: str = "rint",
                 device=None,
                 dtype=None) -> None:
        super(QuantConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups
        self.offset_x = offset_x
        self.round_mode = round_mode
        self.output_dtype = OUTPUT_DTYPE_STR_TO_INT.get(output_dtype, UNKNOWN_OUTPUT_DTYPE)

        self.weight = Parameter(torch.empty((self.out_channels, self.in_channels, *self.kernel_size)), False)
        self.scale = Parameter(torch.empty(self.out_channels), False)
        if bias:
            self.bias = Parameter(torch.empty(self.out_channels, dtype=torch.int32), False)
        else:
            self.register_parameter('bias', None)
        if offset:
            self.offset = Parameter(torch.empty(out_channels, dtype=torch.float32), False)
        else:
            self.register_parameter('offset', None)

    def forward(self, quant_conv2d_input: Tensor) -> Tensor:
        scale_ = self.scale
        if self.scale.dtype == torch.float32:
            scale_ = torch_npu.npu_trans_quant_param(self.scale)
        return torch_npu.npu_quant_conv2d(quant_conv2d_input, self.weight, scale_,
                                          self.output_dtype, self.stride, self.padding, self.dilation, self.groups,
                                          self.offset_x, self.round_mode, self.bias, self.offset)

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.common_types import _size_2_t, _size_4_t
from torch.nn.parameter import Parameter
import torch_npu


class QuantConv2d(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: _size_2_t,
                 stride: _size_2_t = 1,
                 padding: _size_4_t = 0,
                 dilation: _size_2_t = 1,
                 groups: int = 1,
                 bias: bool = True,
                 offset: bool = False,
                 offset_x: int = 0,
                 round_mode: str = "rint",
                 output_dtype=None,
                 device=None,
                 dtype=None) -> None:
        super(QuantConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.weight = Parameter(torch.empty((self.out_channels, self.in_channels, *kernel_size)), False)
        self.scale = Parameter(torch.empty(self.out_channels), False)
        if bias:
            self.bias = Parameter(torch.empty(self.out_channels, dtype=torch.int32), False)
        else:
            self.register_parameter('bias', None)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.offset = None
        self.offset_x = offset_x
        self.round_mode = round_mode
        self.output_dtype = output_dtype

    def forward(self, quant_conv2d_input: Tensor) -> Tensor:
        scale_ = self.scale
        if self.scale.dtype == torch.float32:
            scale_ = torch_npu.npu_trans_quant_param(self.scale)
        return torch_npu.npu_quant_matmul(quant_conv2d_input, self.weight, scale_, self.bias, self.offset,
                                          self.output_dtype, self.stride, self.padding, self.dilation, self.groups,
                                          self.offset_x, self.round_mode)

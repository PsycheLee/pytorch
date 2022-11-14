
from typing import Optional
import torch
from torch.onnx import symbolic_helper
import torc_npu

'''
# template 
class wrapper_${op_name}(torch.autogard.Function):
    ```
    op_name(*args, **kwargs) -> (Tensor, Tensor)

    ```
    @staticmethod
    def forward(ctx, *args, **kwargs):
        return torch_npu._C._VariableFunctionsClass.${op_name}(*args, **kwargs)

    @staticmethod  
    def symbolic(g, arg_1: torch.Tensor, arg_2: torch.Tensor, arg_3: int, arg_4: Scalar,
                 arg_5: int[], arg_6: float, arg_7: str, arg_8: bool):

        return g.op("torch::"+str(${op_name}), arg_1, arg_2, arg_3_i=arg_3,
                arg_4_f=arg_4, arg_5_is=arg_5, arg_6_f=arg_6, arg_7_s=arg_7,
                arg_8_i=arg_8, outputs=2)
'''


class wrapper_npu_sort_v2(torch.autogard.Function):

    @staticmethod
    def forward(ctx, *args, **kwargs):
        return torch_npu._C._VariableFunctionsClass.npu_sort_v2(*args, **kwargs)

    @staticmethod
    def symbolic(g, self: torch.Tensor, dim: int = -1, descending: bool = False):
        return g.op("torch_npu::npu_sort_v2", self, dim_i=dim, descending_i=descending)


class wrapper_npu_max(torch.autogard.Function):
    
    @staticmethod
    def forward(ctx, *args, **kwargs):
        return torch_npu._C._VariableFunctionsClass.npu_max(*args, **kwargs)

    @staticmethod
    def symbolic(g, self: torch.Tensor, dim: int = -1, keepdim: bool = False):
        return g.op("torch_npu::npu_max", self, dim_i=dim, keepdim_i=keepdim, outputs=2)


class wrapper_npu_bmmV2(torch.autogard.Function):
    
    @staticmethod
    def forward(ctx, *args, **kwargs):
        return torch_npu._C._VariableFunctionsClass.npu_bmmV2(*args, **kwargs)

    @staticmethod
    def symbolic(g, self: torch.Tensor, mat2: torch.Tensor, output_sizes: int[]):
        return g.op("torch_npu::npu_bmmV2", self, mat2, output_sizes_is=output_sizes)


class wrapper_npu_deformable_conv2d(torch.autogard.Function):
    
    @staticmethod
    def forward(ctx, *args, **kwargs):
        return torch_npu._C._VariableFunctionsClass.npu_deformable_conv2d(*args, **kwargs)

    @staticmethod
    def symbolic(g, input: torch.Tensor, weight: torch.Tensor, offset: torch.Tensor, bias: Optional[torch.Tensor],
                 kernel_size: int[2], stride: int[], padding: int[], dilation: int[] =[1,1,1,1], groups: int = 1,
                deformable_groups: int = 1, modulated: bool = True):
        if symbolic_helper.is_none(bias):
            bias = g.op("Constant", value_t=torch.Tensor([], dtype=torch.float32))
        
        return g.op("torch_npu::npu_deformable_conv2d", input, weight, offset, bias, kernel_size_is=kernel_size,
                    stride_is=stride, padding_is=padding, dilation_is=dilation, groups_i=groups,
                    deformable_groups_i=deformable_groups, modulated_i=modulated)


def apply_wrapper_ops():
    torch.npu_sort_v2 = wrapper_npu_sort_v2.apply
    torch.npu_max = wrapper_npu_max.apply
    torch.npu_bmmV2 = wrapper_npu_bmmV2.apply
    torch.npu_deformable_conv2d = wrapper_npu_deformable_conv2d.apply

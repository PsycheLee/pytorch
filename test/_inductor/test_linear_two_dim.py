
import os
import torch
import torch_npu
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from torch.nn import *


class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, arg4_1, view_3, permute):
        addmm = torch.ops.aten.addmm.default(arg4_1, view_3, permute)
        view_4 = torch.ops.aten.view.default(addmm, [128, 300, 384])
        view_5 = torch.ops.aten.view.default(view_4, [128, 300, 3, 128])
        unsqueeze = torch.ops.aten.unsqueeze.default(view_5, 0)
        permute_1 = torch.ops.aten.permute.default(unsqueeze, [3, 1, 2, 0, 4])
        squeeze = torch.ops.aten.squeeze.dim(permute_1, -2)
        clone = torch.ops.aten.clone.default(squeeze, memory_format = torch.contiguous_format)
        select = torch.ops.aten.select.int(clone, 0, 0)
        view_6 = torch.ops.aten.view.default(select, [128, 2400, 16])
        permute_2 = torch.ops.aten.permute.default(view_6, [1, 0, 2])
        mul_1 = torch.ops.aten.mul.Tensor(permute_2, 0.25)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(mul_1, 0)
        return (unsqueeze_1,)
        
mod = Repro()

if __name__ == '__main__':
    with torch.no_grad():
        arg4_1 = rand_strided((384, ), (1, ), device='npu', dtype=torch.float32)
        view_3 = rand_strided((38400, 128), (128, 1), device='npu', dtype=torch.float32)
        permute = rand_strided((128, 384), (1, 128), device='npu', dtype=torch.float32)
        compile_mod = torch.compile(mod, backend="inductor", dynamic=False)
        compile_res = compile_mod(arg4_1, view_3, permute)
        eager_res = mod(arg4_1, view_3, permute)
        torch.testing.assert_close(compile_res, eager_res)

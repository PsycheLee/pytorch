from torch.library import triton_op,wrap_triton
import torch
import triton
from triton import language as t1
import torch_npu
@triton("mylib::mysin",mutates_args = {})
def mysin(x:torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = x.numel()
    wrap_triton(sin_kernel)[(n_elements,)](x,out,n_elements,BLOCK_SIZE=4)

@triton.jit
def sin_kernel(
        in_ptr0,out_ptr,n_elements,BLOCK_SIZE:"t1.constexpr"
):
    pid = t1.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + t1.arange(0,BLOCK_SIZE)
    mask = offsets < n_elements
    x = t1.load(in_ptr0 + offsets,mask=mask)
    output = t1.sin(x)
    t1.store(out_ptr + offsets, output, mask = mask)
x = torch.tensor([0.2442,1.4222,0.7875],device = 'npu,0')
y = mysin(x)
z = torch.ops.mylib.mysin.default(x)
def fun(x):
    return mysin(x) + x
k = torch.compile(fun(x))
assert torch.allclose(k,x.sin())
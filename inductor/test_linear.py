import torch
import torch_npu

a = torch.rand((128, 256), device='npu')
b = torch.rand((256, 128), device='npu')

def eager_fn(a, b):
    b_t = b.transpose(0, 1)
    c = a + b_t
    d = c + a
    return d

inductor_fn = torch.compile(eager_fn, backend='inductor', dynamic=False)
inductor_fn(a, b)

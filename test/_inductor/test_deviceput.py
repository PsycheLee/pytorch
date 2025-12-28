import torch
import torch_npu
from torch import device

class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self):
        iota = torch.ops.prims.iota.default(50, start = 0, step = 1, dtype = torch.int64, device = device(type='cpu'), requires_grad = False)
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        expand = torch.ops.aten.expand.default(unsqueeze_23, [16, -1]);  unsqueeze_23 = None
        device_put = torch.ops.prims.device_put.default(expand, device(type='npu', index=0));  expand = None
        convert_element_type = torch.ops.prims.convert_element_type.default(device_put, torch.int64);  device_put = None
        return convert_element_type

mod = Repro()
mod = torch.compile(mod, backend="inductor", dynamic=False)

if __name__ == '__main__':
    with torch.no_grad():
        mod()
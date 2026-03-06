#!/usr/bin/env python3
import torch
import torch_npu  # noqa: F401


class SimpleModel(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor):
        x = a * b
        y = x + b
        return y


def main():
    if not torch.npu.is_available():
        raise RuntimeError("NPU device is not available.")

    torch.manual_seed(0)
    model = SimpleModel().eval()

    a = torch.randn(2, 3, device="npu", dtype=torch.float16)
    b = torch.randn(2, 3, device="npu", dtype=torch.float16)

    with torch.no_grad():
        compiled_model = torch.compile(model, backend="inductor", fullgraph=True)
        out = compiled_model(a, b)

    print("bisheng compiler output:")
    print(out)


if __name__ == "__main__":
    main()

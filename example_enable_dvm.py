#!/usr/bin/env python3
import torch
import torch_npu  # noqa: F401

from torch_npu._inductor.dvm.graph_fusion import DvmGraphFusionPatch


class MulDivModel(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
        x = a * b
        y = x / c
        return y


def main():
    if not torch.npu.is_available():
        raise RuntimeError("NPU device is not available.")

    torch.manual_seed(0)
    model = MulDivModel().eval()

    a = torch.randn(256, 256, device="npu", dtype=torch.float16)
    b = torch.randn(256, 256, device="npu", dtype=torch.float16)
    # 防止除零，避免不必要的 NaN 干扰验证
    c = torch.randn(256, 256, device="npu", dtype=torch.float16).abs() + 0.1

    with torch.no_grad():
        eager_out = model(a, b, c)
        with DvmGraphFusionPatch():
            compiled_model = torch.compile(model, backend="inductor")
            compile_out = compiled_model(a, b, c)

    torch.testing.assert_close(eager_out, compile_out, atol=2e-3, rtol=2e-3)
    print("PASS: mul/div demo finished (eager == compile).")


if __name__ == "__main__":
    main()

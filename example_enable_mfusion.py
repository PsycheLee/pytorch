#!/usr/bin/env python3
import torch
import torch_npu  # noqa: F401

from torch_npu._inductor.mfusion.graph_fusion import MFusionPatch


class MFusionModel(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor):
        x = a * b
        y = x * b
        return y


def main():
    if not torch.npu.is_available():
        raise RuntimeError("NPU device is not available.")

    # 让 mfusion 走 DVM 分支（避免 AKG 依赖要求）
    # 如需走 AKG，可在外部改成 TORCHINDUCTOR_USE_AKG=1
    torch.manual_seed(0)
    model = MFusionModel().eval()

    a = torch.randn(2, 3, device="npu", dtype=torch.float16)
    b = torch.randn(2, 3, device="npu", dtype=torch.float16)

    with torch.no_grad():
        with MFusionPatch():
            compiled_model = torch.compile(model, backend="inductor", fullgraph=True)
            out = compiled_model(a, b)

    print("mfusion output:")
    print(out)


if __name__ == "__main__":
    main()

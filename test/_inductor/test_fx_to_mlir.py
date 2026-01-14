"""
Test convert PyTorch FX to Torch MLIR.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..torch_npu._inductor.fx_to_mlir.fx_to_mlir import trace_model_with_fx, convert_with_fx_importer, save_mlir_to_file


def test_convert_fx_to_mlir():
    class SimpleConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(16)
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(32)
            self.fc = nn.Linear(32 * 8 * 8, 10)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x):
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.max_pool2d(x, 2)
            x = torch.flatten(x, 1)
            x = self.dropout(x)
            x = self.fc(x)
            return x

    model = SimpleConvNet()
    example_input = torch.randn(2, 3, 32, 32)
    model_name = "SimpleConvNet"

    # 1. Get fx by trace and make_fx.
    traced_model = trace_model_with_fx(model, example_input)

    # 2. Convert fx to mlir.
    mlir_module = convert_with_fx_importer(traced_model)

    # 3. Save mlir to file.
    mlir_str = str(mlir_module)
    save_mlir_to_file(mlir_str, model_name)

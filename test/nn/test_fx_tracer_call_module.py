import torch
import torch.fx as fx
import torch.nn as nn
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestTracerCallModule(TestCase):

    def test_call_module_with_linear(self):
        class SimpleModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 5)

            def forward(self, x):
                return self.linear(x)

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        x = torch.randn(3, 10)
        result = tracer.call_module(model.linear, model.linear.forward, (x,), {})

        self.assertIsNotNone(result)

    def test_call_module_with_conv2d(self):
        class SimpleModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 16, 3, padding=1)

            def forward(self, x):
                return self.conv(x)

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        x = torch.randn(1, 3, 32, 32)
        result = tracer.call_module(model.conv, model.conv.forward, (x,), {})

        self.assertIsNotNone(result)

    def test_call_module_with_relu(self):
        class SimpleModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.relu = nn.ReLU()

            def forward(self, x):
                return self.relu(x)

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        x = torch.randn(3, 4)
        result = tracer.call_module(model.relu, model.relu.forward, (x,), {})

        self.assertIsNotNone(result)

    def test_call_module_with_sequential(self):
        class SimpleModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.seq = nn.Sequential(
                    nn.Linear(5, 10),
                    nn.ReLU(),
                    nn.Linear(10, 5)
                )

            def forward(self, x):
                return self.seq(x)

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        x = torch.randn(3, 5)
        result = tracer.call_module(model.seq, model.seq.forward, (x,), {})

        self.assertIsNotNone(result)

    def test_call_module_with_dropout(self):
        class SimpleModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = nn.Dropout(0.5)

            def forward(self, x):
                return self.dropout(x)

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        x = torch.randn(3, 4)
        result = tracer.call_module(model.dropout, model.dropout.forward, (x,), {})

        self.assertIsNotNone(result)

    def test_call_module_with_batchnorm(self):
        class SimpleModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm2d(16)

            def forward(self, x):
                return self.bn(x)

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        x = torch.randn(1, 16, 8, 8)
        result = tracer.call_module(model.bn, model.bn.forward, (x,), {})

        self.assertIsNotNone(result)


if __name__ == "__main__":
    run_tests()
    
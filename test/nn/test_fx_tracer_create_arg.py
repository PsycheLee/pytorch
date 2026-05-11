import torch
import torch.fx as fx
import torch.nn as nn
from torch.testing._internal.common_utils import run_tests, TestCase

import torch_npu  # noqa: F401


class TestTracerCreateArg(TestCase):

    def test_create_arg_with_tensor(self):
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x + 1

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        tensor = torch.randn(2, 3)
        result = tracer.create_arg(tensor)

        self.assertIsNotNone(result)

    def test_create_arg_with_tensor_list(self):
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        tensor_list = [torch.randn(2, 2), torch.randn(2, 2)]
        result = tracer.create_arg(tensor_list)

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)

    def test_create_arg_with_dict(self):
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        tensor_dict = {"a": torch.randn(2, 2), "b": torch.randn(2, 2)}
        result = tracer.create_arg(tensor_dict)

        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), {"a", "b"})

    def test_create_arg_with_tuple(self):
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        tensor_tuple = (torch.randn(2, 2), torch.randn(2, 2))
        result = tracer.create_arg(tensor_tuple)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_create_arg_with_none(self):
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        result = tracer.create_arg(None)

        self.assertIsNone(result)

    def test_create_arg_with_basic_types(self):
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        tracer.trace(model)

        self.assertEqual(tracer.create_arg(42), 42)
        self.assertEqual(tracer.create_arg(3.14), 3.14)
        self.assertEqual(tracer.create_arg("hello"), "hello")
        self.assertTrue(tracer.create_arg(True))


if __name__ == "__main__":
    run_tests()

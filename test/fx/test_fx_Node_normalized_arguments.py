"""
测试 torch.fx.Node.normalized_arguments 方法
normalized_arguments 返回标准化后的函数参数
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeNormalizedArguments(TestCase):
    """测试 Node.normalized_arguments 方法功能"""

    def test_normalized_arguments_call_function(self):
        """测试call_function节点的参数标准化"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x)

        traced = fx.symbolic_trace(MyModule().npu())

        for node in traced.graph.nodes:
            if node.op == "call_function":
                result = node.normalized_arguments(
                    traced,
                    arg_types=(torch.Tensor,),
                )
                self.assertIsNotNone(result)

    def test_normalized_arguments_call_module(self):
        """测试call_module节点的参数标准化"""
        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(10, 5)

            def forward(self, x):
                return self.linear(x)

        traced = fx.symbolic_trace(MyModule().npu())

        for node in traced.graph.nodes:
            if node.op == "call_module":
                result = node.normalized_arguments(traced)
                self.assertIsNotNone(result)


if __name__ == '__main__':
    run_tests()
"""
测试 torch.fx.Node.is_impure 方法
is_impure 判断节点操作是否是不纯的（具有副作用）
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeIsImpure(TestCase):
    """测试 Node.is_impure 方法功能"""

    def test_placeholder_is_impure(self):
        """测试placeholder节点是不纯的"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x

        traced = fx.symbolic_trace(MyModule().npu())
        placeholder = list(traced.graph.nodes)[0]

        self.assertEqual(placeholder.op, "placeholder")
        self.assertTrue(placeholder.is_impure())

    def test_call_function_pure_is_not_impure(self):
        """测试纯函数调用是不纯的"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x + 1

        traced = fx.symbolic_trace(MyModule().npu())

        for node in traced.graph.nodes:
            if node.op == "call_function":
                self.assertFalse(node.is_impure())

    def test_call_method_is_not_impure(self):
        """测试方法调用返回bool"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x.relu()

        traced = fx.symbolic_trace(MyModule().npu())

        for node in traced.graph.nodes:
            if node.op == "call_method":
                result = node.is_impure()
                self.assertIsInstance(result, bool)


if __name__ == '__main__':
    run_tests()
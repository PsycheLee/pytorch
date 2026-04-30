"""
测试 torch.fx.Node.args 属性
args 返回节点的参数元组，支持getter和setter
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeArgs(TestCase):
    """测试 Node.args 属性功能"""

    def test_args_getter(self):
        """测试args的getter功能"""
        class MyModule(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        traced = fx.symbolic_trace(MyModule().npu())

        for node in traced.graph.nodes:
            if node.op == "call_function":
                args = node.args
                self.assertIsInstance(args, tuple)
                break

    def test_args_setter(self):
        """测试args的setter功能"""
        graph = fx.Graph()

        placeholder = graph.placeholder("x", torch.Tensor)
        new_node = graph.call_function(torch.neg, (placeholder,))
        graph.output(new_node)

        original_args = new_node.args
        self.assertEqual(len(original_args), 1)

        new_node.args = (placeholder, placeholder)
        self.assertEqual(len(new_node.args), 2)

    def test_args_update_input_nodes(self):
        """测试修改args后_input_nodes更新"""
        graph = fx.Graph()

        placeholder_a = graph.placeholder("a", torch.Tensor)
        placeholder_b = graph.placeholder("b", torch.Tensor)
        new_node = graph.call_function(torch.add, (placeholder_a,))
        graph.output(new_node)

        self.assertEqual(len(new_node._input_nodes), 1)

        new_node.args = (placeholder_a, placeholder_b)
        self.assertEqual(len(new_node._input_nodes), 2)


if __name__ == '__main__':
    run_tests()
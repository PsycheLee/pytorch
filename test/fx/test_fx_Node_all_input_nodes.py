"""
测试 torch.fx.Node.all_input_nodes 属性
all_input_nodes 返回当前节点的所有输入节点列表
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeAllInputNodes(TestCase):
    """测试 Node.all_input_nodes 属性功能"""

    def test_all_input_nodes_from_args(self):
        """测试从args中提取输入节点"""
        class MyModule(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        traced = fx.symbolic_trace(MyModule().npu())
        nodes = list(traced.graph.nodes)

        for node in nodes:
            if node.op == "call_function":
                input_nodes = node.all_input_nodes
                self.assertIsInstance(input_nodes, list)
                for inp in input_nodes:
                    self.assertIsInstance(inp, fx.Node)

    def test_all_input_nodes_placeholder(self):
        """测试placeholder节点的输入节点为空"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x

        traced = fx.symbolic_trace(MyModule().npu())
        placeholder = list(traced.graph.nodes)[0]

        self.assertEqual(placeholder.op, "placeholder")
        self.assertEqual(placeholder.all_input_nodes, [])

    def test_all_input_nodes_single_input(self):
        """测试单个输入节点的提取"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x.relu()

        traced = fx.symbolic_trace(MyModule().npu())

        for node in traced.graph.nodes:
            if node.op == "call_method":
                input_nodes = node.all_input_nodes
                self.assertEqual(len(input_nodes), 1)
                break


if __name__ == '__main__':
    run_tests()
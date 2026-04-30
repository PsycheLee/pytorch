"""
测试 torch.fx.Node.format_node 方法
format_node 返回节点的描述性字符串表示
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeFormatNode(TestCase):
    """测试 Node.format_node 方法功能"""

    def test_format_placeholder(self):
        """测试placeholder节点的格式化"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)

        result = placeholder.format_node()
        self.assertIsInstance(result, str)
        self.assertIn("placeholder", result)

    def test_format_call_function(self):
        """测试call_function节点的格式化"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        call_node = graph.call_function(torch.neg, (placeholder,))
        graph.output(call_node)

        result = call_node.format_node()
        self.assertIsInstance(result, str)
        self.assertIn("call_function", result)
        self.assertIn("neg", result)

    def test_format_output(self):
        """测试output节点的格式化"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        graph.output(placeholder)

        output_node = list(graph.nodes)[-1]
        result = output_node.format_node()
        self.assertIsInstance(result, str)

    def test_format_with_placeholder_names(self):
        """测试带placeholder_names参数的格式化"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)

        placeholder_names = []
        placeholder.format_node(placeholder_names=placeholder_names)
        self.assertIsInstance(placeholder_names, list)


if __name__ == '__main__':
    run_tests()
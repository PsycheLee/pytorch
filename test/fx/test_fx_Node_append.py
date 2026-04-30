"""
测试 torch.fx.Node.append 方法
append 用于在当前节点之后插入一个新节点
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeAppend(TestCase):
    """测试 Node.append 方法功能"""

    def test_append_node(self):
        """测试在节点后追加新节点"""
        graph = fx.Graph()

        placeholder = graph.placeholder("x", torch.Tensor)
        call_node = graph.call_function(torch.neg, (placeholder,))
        output = graph.output(call_node)

        new_node = graph.call_function(torch.relu, (placeholder,))
        call_node.append(new_node)

        self.assertEqual(new_node.next, output)
        self.assertEqual(call_node.next, new_node)

    def test_append_preserves_order(self):
        """测试追加后节点顺序正确"""
        graph = fx.Graph()

        node_a = graph.placeholder("a", torch.Tensor)
        node_b = graph.placeholder("b", torch.Tensor)
        output = graph.output(node_b)

        new_node = graph.call_function(torch.neg, (node_a,))
        node_a.append(new_node)

        node_list = list(graph.nodes)
        self.assertLess(node_list.index(new_node), node_list.index(output))


if __name__ == '__main__':
    run_tests()
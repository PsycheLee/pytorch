"""
测试 torch.fx.Node.prepend 方法
prepend 用于在当前节点之前插入一个新节点
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodePrepend(TestCase):
    """测试 Node.prepend 方法功能"""

    def test_prepend_node(self):
        """测试在节点前插入新节点"""
        graph = fx.Graph()

        placeholder = graph.placeholder("x", torch.Tensor)
        get_attr = graph.get_attr("param")
        output = graph.output(get_attr)

        new_node = graph.call_function(torch.relu, (placeholder,))
        output.prepend(new_node)

        self.assertEqual(new_node.next, output)
        self.assertIsNotNone(output.prev)

    def test_prepend_preserves_order(self):
        """测试插入后节点顺序正确"""
        graph = fx.Graph()

        node_a = graph.placeholder("a", torch.Tensor)
        node_b = graph.placeholder("b", torch.Tensor)
        output = graph.output(node_b)

        new_node = graph.call_function(torch.neg, (node_a,))
        output.prepend(new_node)

        node_list = list(graph.nodes)
        self.assertLess(node_list.index(new_node), node_list.index(output))


if __name__ == '__main__':
    run_tests()
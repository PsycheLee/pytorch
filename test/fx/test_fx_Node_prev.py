"""
测试 torch.fx.Node.prev 属性
prev 返回链表中的上一个节点
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodePrev(TestCase):
    """测试 Node.prev 属性功能"""

    def test_prev_returns_prev_node(self):
        """测试返回上一个节点"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x + 1

        traced = fx.symbolic_trace(MyModule().npu())
        nodes = list(traced.graph.nodes)

        if len(nodes) >= 2:
            self.assertEqual(nodes[1].prev, nodes[0])

    def test_prev_is_node_type(self):
        """测试prev返回Node类型"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x.relu()

        traced = fx.symbolic_trace(MyModule().npu())
        nodes = list(traced.graph.nodes)

        for node in nodes[1:]:
            prev_node = node.prev
            self.assertIsInstance(prev_node, fx.Node)


if __name__ == '__main__':
    run_tests()
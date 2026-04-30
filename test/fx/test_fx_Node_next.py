"""
测试 torch.fx.Node.next 属性
next 返回链表中的下一个节点
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeNext(TestCase):
    """测试 Node.next 属性功能"""

    def test_next_returns_next_node(self):
        """测试返回下一个节点"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x + 1

        traced = fx.symbolic_trace(MyModule().npu())
        nodes = list(traced.graph.nodes)

        if len(nodes) >= 2:
            self.assertEqual(nodes[0].next, nodes[1])

    def test_next_is_node_type(self):
        """测试next返回Node类型"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x.relu()

        traced = fx.symbolic_trace(MyModule().npu())
        nodes = list(traced.graph.nodes)

        for node in nodes[:-1]:
            next_node = node.next
            self.assertIsInstance(next_node, fx.Node)


if __name__ == '__main__':
    run_tests()
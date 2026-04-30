"""
测试 torch.fx.Node.insert_arg 方法
insert_arg 用于在参数列表的指定位置插入新参数
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeInsertArg(TestCase):
    """测试 Node.insert_arg 方法功能"""

    def test_insert_arg_at_beginning(self):
        """测试在参数开头插入"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        existing = graph.call_function(torch.neg, (placeholder,))
        graph.output(existing)

        new_input = graph.get_attr("y")
        existing.insert_arg(0, new_input)

        self.assertEqual(existing.args[0], new_input)

    def test_insert_arg_at_middle(self):
        """测试在参数中间插入"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        call_node = graph.call_function(torch.add, (placeholder, placeholder))
        graph.output(call_node)

        new_input = graph.get_attr("y")
        call_node.insert_arg(1, new_input)

        self.assertEqual(call_node.args[1], new_input)
        self.assertEqual(len(call_node.args), 3)

    def test_insert_arg_at_end(self):
        """测试在参数末尾追加"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        call_node = graph.call_function(torch.add, (placeholder,))
        graph.output(call_node)

        new_input = graph.get_attr("y")
        call_node.insert_arg(1, new_input)

        self.assertEqual(call_node.args[-1], new_input)

    def test_insert_arg_updates_input_nodes(self):
        """测试插入参数后_input_nodes更新"""
        graph = fx.Graph()
        placeholder_a = graph.placeholder("a", torch.Tensor)
        placeholder_b = graph.placeholder("b", torch.Tensor)
        call_node = graph.call_function(torch.add, (placeholder_a,))
        graph.output(call_node)

        self.assertEqual(len(call_node._input_nodes), 1)

        call_node.insert_arg(1, placeholder_b)
        self.assertEqual(len(call_node._input_nodes), 2)


if __name__ == '__main__':
    run_tests()
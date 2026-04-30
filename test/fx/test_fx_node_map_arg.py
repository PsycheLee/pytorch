"""
测试 torch.fx.node.map_arg 函数
map_arg 对参数中的Node应用函数，非Node值保持不变
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxMapArg(TestCase):
    """测试 map_arg 函数功能"""

    def test_map_arg_only_applies_to_nodes(self):
        """测试仅对Node应用函数"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        graph.output(placeholder)

        def double_node(n):
            return n

        result = fx.node.map_arg((1, 2, placeholder), double_node)
        self.assertEqual(result[0], 1)
        self.assertEqual(result[1], 2)
        self.assertEqual(result[2], placeholder)

    def test_map_arg_tuple(self):
        """测试tuple参数处理"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        graph.output(placeholder)

        result = fx.node.map_arg((placeholder, "str"), lambda x: x)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], placeholder)

    def test_map_arg_non_node_unchanged(self):
        """测试非Node值保持不变"""
        graph = fx.Graph()
        graph.placeholder("x", torch.Tensor)
        graph.output(None)

        original_value = 42
        result = fx.node.map_arg(original_value, lambda x: x)
        self.assertEqual(result, original_value)

    def test_map_arg_callable_check(self):
        """测试fn必须是可调用对象"""
        self.assertRaises(AssertionError, fx.node.map_arg, (1,), "not_callable")


if __name__ == '__main__':
    run_tests()
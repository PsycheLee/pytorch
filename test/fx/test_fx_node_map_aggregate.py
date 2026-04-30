"""
测试 torch.fx.node.map_aggregate 函数
map_aggregate 对参数中的所有Node递归应用函数
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxMapAggregate(TestCase):
    """测试 map_aggregate 函数功能"""

    def test_map_aggregate_tuple(self):
        """测试tuple的递归处理"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        graph.output(placeholder)

        def add_suffix(n):
            if isinstance(n, fx.Node):
                return n
            return str(n) + "_processed"

        result = fx.node.map_aggregate(("a", "b", placeholder), add_suffix)
        self.assertIsInstance(result, tuple)
        self.assertEqual(result[0], "a_processed")
        self.assertEqual(result[2], placeholder)

    def test_map_aggregate_list(self):
        """测试list的递归处理"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        graph.output(placeholder)

        result = fx.node.map_aggregate([1, 2, placeholder], lambda x: x)
        self.assertIsInstance(result, list)

    def test_map_aggregate_dict(self):
        """测试dict的递归处理"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        graph.output(placeholder)

        result = fx.node.map_aggregate({"a": placeholder, "b": 1}, lambda x: x)
        self.assertIsInstance(result, dict)

    def test_map_aggregate_slice(self):
        """测试slice的递归处理"""
        graph = fx.Graph()
        placeholder_start = graph.placeholder("start", torch.Tensor)
        placeholder_stop = graph.placeholder("stop", torch.Tensor)
        graph.output(placeholder_start)

        s = slice(placeholder_start, placeholder_stop, 1)
        result = fx.node.map_aggregate(s, lambda x: x)

        self.assertIsInstance(result, slice)
        self.assertEqual(result.start, placeholder_start)
        self.assertEqual(result.stop, placeholder_stop)


if __name__ == '__main__':
    run_tests()

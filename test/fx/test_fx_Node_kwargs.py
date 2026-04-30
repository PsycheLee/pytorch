"""
测试 torch.fx.Node.kwargs 属性
kwargs 返回节点的关键字参数字典，支持getter和setter
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeKwargs(TestCase):
    """测试 Node.kwargs 属性功能"""

    def test_kwargs_getter(self):
        """测试kwargs的getter功能"""
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return x.clamp(min=0.0, max=1.0)

        traced = fx.symbolic_trace(MyModule().npu())

        for node in traced.graph.nodes:
            if node.op == "call_method":
                kwargs = node.kwargs
                self.assertIsInstance(kwargs, dict)
                self.assertIn("min", kwargs)
                self.assertIn("max", kwargs)
                break

    def test_kwargs_setter(self):
        """测试kwargs的setter功能"""
        graph = fx.Graph()
        placeholder = graph.placeholder("x", torch.Tensor)
        new_node = graph.call_function(torch.clamp, (placeholder,), {"min": 0})
        graph.output(new_node)

        original_kwargs = new_node.kwargs
        self.assertEqual(original_kwargs["min"], 0)

        new_node.kwargs = {"min": -1, "max": 1}
        self.assertEqual(new_node.kwargs["min"], -1)
        self.assertEqual(new_node.kwargs["max"], 1)

    def test_kwargs_update_input_nodes(self):
        """测试修改kwargs后_input_nodes更新"""
        graph = fx.Graph()
        placeholder_a = graph.placeholder("a", torch.Tensor)
        placeholder_b = graph.placeholder("b", torch.Tensor)
        new_node = graph.call_function(torch.add, (placeholder_a,), {})
        graph.output(new_node)

        self.assertEqual(len(new_node._input_nodes), 1)

        new_node.kwargs = {"other": placeholder_b}
        self.assertEqual(len(new_node._input_nodes), 2)


if __name__ == '__main__':
    run_tests()
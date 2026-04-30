"""
测试 torch.fx.node 模块中的 _type_repr 函数
_type_repr 用于将对象转换为可读的字符串表示，特殊处理类型对象
"""

import types

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxTypeRepr(TestCase):
    """测试 _type_repr 函数功能"""

    def test_type_repr_builtin_types(self):
        """测试内置类型的字符串表示"""
        result = fx.node._type_repr(int)
        self.assertEqual(result, "int")

        result = fx.node._type_repr(str)
        self.assertEqual(result, "str")

        result = fx.node._type_repr(list)
        self.assertEqual(result, "list")

    def test_type_repr_torch_types(self):
        """测试torch类型的字符串表示"""
        result = fx.node._type_repr(torch.Tensor)
        self.assertIsInstance(result, str)
        self.assertIn("torch", result)

        result = fx.node._type_repr(torch.device)
        self.assertIsInstance(result, str)
        self.assertIn("torch", result)

    def test_type_repr_function(self):
        """测试函数对象的字符串表示"""
        result = fx.node._type_repr(torch.add)
        self.assertIsInstance(result, str)

    def test_type_repr_ellipsis(self):
        """测试省略号的字符串表示"""
        result = fx.node._type_repr(...)
        self.assertEqual(result, "...")

    def test_type_repr_non_type(self):
        """测试非类型对象的repr"""
        result = fx.node._type_repr(42)
        self.assertEqual(result, "42")

        result = fx.node._type_repr("hello")
        self.assertEqual(result, "'hello'")


if __name__ == '__main__':
    run_tests()
import unittest

import torch
import torch.fx as fx
import torch.nn as nn
import torch_npu


class TestTracerCreateArg(unittest.TestCase):
    """测试 torch.fx.Tracer.create_arg 核心功能"""

    def test_create_arg_with_tensor_in_graph(self):
        """测试在 graph 构建过程中 create_arg 处理 tensor"""
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x + 1

        model = SimpleModule()
        tracer = fx.Tracer()
        # 通过 trace 过程自动初始化 tracer 的 root 属性
        graph = tracer.trace(model)
        
        # 创建测试 tensor
        tensor = torch.randn(2, 3)
        
        # 直接调用 create_arg 应该能正常工作
        result = tracer.create_arg(tensor)
        self.assertIsNotNone(result)

    def test_create_arg_with_tensor_list_in_graph(self):
        """测试 create_arg 处理 tensor 列表"""
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        graph = tracer.trace(model)
        
        tensor_list = [torch.randn(2, 2), torch.randn(2, 2)]
        result = tracer.create_arg(tensor_list)
        
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)

    def test_create_arg_with_dict_in_graph(self):
        """测试 create_arg 处理字典"""
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        graph = tracer.trace(model)
        
        tensor_dict = {"a": torch.randn(2, 2), "b": torch.randn(2, 2)}
        result = tracer.create_arg(tensor_dict)
        
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), {"a", "b"})

    def test_create_arg_with_none_in_graph(self):
        """测试 create_arg 处理 None 值"""
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        graph = tracer.trace(model)
        
        result = tracer.create_arg(None)
        self.assertIsNone(result)

    def test_create_arg_with_basic_types_in_graph(self):
        """测试 create_arg 处理基础类型"""
        class SimpleModule(nn.Module):
            def forward(self, x):
                return x

        model = SimpleModule()
        tracer = fx.Tracer()
        graph = tracer.trace(model)
        
        int_result = tracer.create_arg(42)
        self.assertEqual(int_result, 42)
        
        float_result = tracer.create_arg(3.14)
        self.assertEqual(float_result, 3.14)
        
        str_result = tracer.create_arg("hello")
        self.assertEqual(str_result, "hello")
        
        bool_result = tracer.create_arg(True)
        self.assertTrue(bool_result)


if __name__ == "__main__":
    unittest.main()
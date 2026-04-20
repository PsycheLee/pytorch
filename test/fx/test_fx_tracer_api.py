"""
Add validation cases for torch.fx.Tracer/Transformer APIs on NPU:

1. test/test_fx.py from PyTorch community lacks direct test cases for these APIs:
   - torch.fx.Tracer.trace
   - torch.fx.Tracer.path_of_module
   - torch.fx.Tracer.iter
   - torch.fx.Tracer.keys
   - torch.fx.Tracer.proxy
   - torch.fx.Tracer.to_bool
   - torch.fx.Transformer.call_function
   - torch.fx.Transformer.call_module
   - torch.fx.Transformer.get_attr
   - torch.fx.Transformer.placeholder

2. This file validates the core functionality of these APIs on NPU environment.
   These are functional APIs (pure Python-level graph operations) that don't
   require CPU/NPU comparison.
"""

import torch
from torch.fx import Tracer, symbolic_trace, Transformer, GraphModule
from torch.fx.proxy import Proxy, TraceError
from torch.testing._internal.common_utils import TestCase, run_tests


class TestTracerTrace(TestCase):
    """Test torch.fx.Tracer.trace method."""

    def test_trace_function(self):
        """验证trace对函数的符号追踪能力"""
        # 定义简单函数
        def fn(x, y):
            return x + y

        # 创建Tracer并追踪函数
        tracer = Tracer()
        graph = tracer.trace(fn)

        # 验证生成的Graph结构有效
        graph.lint()
        self.assertIsNotNone(graph)

    def test_trace_module(self):
        """验证trace对Module的符号追踪能力"""
        # 定义简单Module
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x)

        # 创建Tracer并追踪Module
        tracer = Tracer()
        graph = tracer.trace(MyModule())

        # 验证生成的Graph结构有效
        graph.lint()
        self.assertIsNotNone(graph)


class TestTracerPathOfModule(TestCase):
    """Test torch.fx.Tracer.path_of_module method."""

    def test_path_of_module(self):
        """验证path_of_module获取子模块路径的能力"""
        # 定义嵌套Module结构
        class SubModule(torch.nn.Module):
            def forward(self, x):
                return x

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sub = SubModule()

            def forward(self, x):
                return self.sub(x)

        # 初始化Tracer和Module
        tracer = Tracer()
        mod = MyModule()
        tracer.root = mod

        # 构建submodule_paths映射表
        tracer.submodule_paths = {}
        for name, submod in mod.named_modules():
            if submod is not mod:
                tracer.submodule_paths[submod] = name

        # 验证路径定位结果
        path = tracer.path_of_module(mod.sub)
        self.assertEqual(path, "sub")


class TestTracerIter(TestCase):
    """Test torch.fx.Tracer.iter method."""

    def test_iter_raises_trace_error(self):
        """验证iter对Proxy对象抛出TraceError"""
        # 创建Graph和Node
        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        # 创建Tracer并生成Proxy
        tracer = Tracer()
        tracer.graph = graph
        proxy = tracer.proxy(node)

        # 验证iter抛出TraceError（控制流边界标识）
        self.assertRaises(TraceError, tracer.iter, proxy)


class TestTracerKeys(TestCase):
    """Test torch.fx.Tracer.keys method."""

    def test_keys_method_exists(self):
        """验证keys方法存在于Tracer类"""
        tracer = Tracer()
        self.assertTrue(hasattr(tracer, 'keys'))


class TestTracerProxy(TestCase):
    """Test torch.fx.Tracer.proxy method."""

    def test_proxy_creates_proxy_object(self):
        """验证proxy将Node包装为Proxy对象"""
        # 创建Graph和Node
        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        # 创建Tracer
        tracer = Tracer()
        tracer.graph = graph

        # 验证Proxy创建成功
        proxy = tracer.proxy(node)
        self.assertIsInstance(proxy, Proxy)
        self.assertEqual(proxy.node, node)


class TestTracerToBool(TestCase):
    """Test torch.fx.Tracer.to_bool method."""

    def test_to_bool_raises_trace_error(self):
        """验证to_bool对Proxy对象抛出TraceError"""
        # 创建Graph和Node
        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        # 创建Tracer并生成Proxy
        tracer = Tracer()
        tracer.graph = graph
        proxy = tracer.proxy(node)

        # 验证to_bool抛出TraceError（控制流边界标识）
        self.assertRaises(TraceError, tracer.to_bool, proxy)


class TestTransformerCallFunction(TestCase):
    """Test torch.fx.Transformer.call_function method."""

    def test_call_function(self):
        """验证Transformer对call_function节点的处理能力"""
        # 定义使用torch函数的Module
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x)

        # 符号追踪并转换
        gm = symbolic_trace(MyModule())
        transformed = Transformer(gm).transform()

        # 验证转换后输出形状一致
        input = torch.randn(4, 4)
        result = transformed(input)
        self.assertEqual(result.shape, input.shape)


class TestTransformerCallModule(TestCase):
    """Test torch.fx.Transformer.call_module method."""

    def test_call_module(self):
        """验证Transformer对call_module节点的处理能力"""
        # 定义包含子模块的Module
        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        # 符号追踪并转换
        gm = symbolic_trace(MyModule())
        transformed = Transformer(gm).transform()

        # 验证转换后输出形状一致
        input = torch.randn(2, 4)
        self.assertEqual(transformed(input).shape, input.shape)


class TestTransformerGetAttr(TestCase):
    """Test torch.fx.Transformer.get_attr method."""

    def test_get_attr(self):
        """验证Transformer对get_attr节点的处理能力"""
        # 定义包含参数的Module
        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4, 4))

            def forward(self, x):
                return x + self.weight

        # 符号追踪并转换
        tracer = Tracer()
        graph = tracer.trace(MyModule())
        gm = GraphModule(tracer.root, graph)
        transformed = Transformer(gm).transform()

        # 验证转换后输出形状一致
        input = torch.randn(4, 4)
        result = transformed(input)
        self.assertEqual(result.shape, input.shape)


class TestTransformerPlaceholder(TestCase):
    """Test torch.fx.Transformer.placeholder method."""

    def test_placeholder(self):
        """验证Transformer对placeholder节点的处理能力"""
        # 定义多输入Module
        class MyModule(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        # 符号追踪并转换
        gm = symbolic_trace(MyModule())
        transformed = Transformer(gm).transform()

        # 验证转换后多输入处理正常
        x = torch.randn(4, 4)
        y = torch.randn(4, 4)
        result = transformed(x, y)
        self.assertEqual(result.shape, x.shape)


if __name__ == "__main__":
    run_tests()
import torch
from torch.fx import Tracer, symbolic_trace, Transformer, GraphModule
from torch.fx.proxy import TracerBase, Proxy, TraceError
from torch.testing._internal.common_utils import TestCase, run_tests


class TestTracerTrace(TestCase):
    """Test torch.fx.Tracer.trace method."""

    def test_trace_function(self):
        def fn(x, y):
            return x + y

        tracer = Tracer()
        graph = tracer.trace(fn)
        graph.lint()
        self.assertIsNotNone(graph)

    def test_trace_module(self):
        class MyModule(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x)

        tracer = Tracer()
        graph = tracer.trace(MyModule())
        graph.lint()
        self.assertIsNotNone(graph)


class TestTracerPathOfModule(TestCase):
    """Test torch.fx.Tracer.path_of_module method."""

    def test_path_of_module(self):
        class SubModule(torch.nn.Module):
            def forward(self, x):
                return x

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sub = SubModule()

            def forward(self, x):
                return self.sub(x)

        tracer = Tracer()
        mod = MyModule()
        tracer.root = mod
        tracer.submodule_paths = {}
        for name, submod in mod.named_modules():
            if submod is not mod:
                tracer.submodule_paths[submod] = name

        path = tracer.path_of_module(mod.sub)
        self.assertEqual(path, "sub")


class TestTracerBaseIter(TestCase):
    """Test torch.fx.TracerBase.iter method."""

    def test_iter_raises_trace_error(self):
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        tracer = TracerBase()
        tracer.graph = graph
        proxy = tracer.proxy(node)

        self.assertRaises(TraceError, tracer.iter, proxy)


class TestTracerBaseKeys(TestCase):
    """Test torch.fx.TracerBase.keys method."""

    def test_keys_method_exists(self):
        tracer = TracerBase()
        self.assertTrue(hasattr(tracer, 'keys'))


class TestTracerBaseProxy(TestCase):
    """Test torch.fx.TracerBase.proxy method."""

    def test_proxy_creates_proxy_object(self):
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        tracer = TracerBase()
        tracer.graph = graph

        proxy = tracer.proxy(node)
        self.assertIsInstance(proxy, Proxy)
        self.assertEqual(proxy.node, node)


class TestTracerBaseToBool(TestCase):
    """Test torch.fx.TracerBase.to_bool method."""

    def test_to_bool_raises_trace_error(self):
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        tracer = TracerBase()
        tracer.graph = graph
        proxy = tracer.proxy(node)

        self.assertRaises(TraceError, tracer.to_bool, proxy)


class TestTransformerCallModule(TestCase):
    """Test torch.fx.Transformer.call_module method."""

    def test_call_module(self):
        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        gm = symbolic_trace(MyModule())
        transformed = Transformer(gm).transform()

        input = torch.randn(2, 4)
        self.assertEqual(transformed(input).shape, input.shape)


class TestTransformerGetAttr(TestCase):
    """Test torch.fx.Transformer.get_attr method."""

    def test_get_attr(self):
        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4, 4))

            def forward(self, x):
                return x + self.weight

        tracer = Tracer()
        graph = tracer.trace(MyModule())
        gm = GraphModule(tracer.root, graph)
        transformed = Transformer(gm).transform()

        input = torch.randn(4, 4)
        result = transformed(input)
        self.assertEqual(result.shape, input.shape)


class TestTransformerPlaceholder(TestCase):
    """Test torch.fx.Transformer.placeholder method."""

    def test_placeholder(self):
        class MyModule(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        gm = symbolic_trace(MyModule())
        transformed = Transformer(gm).transform()

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)
        result = transformed(x, y)
        self.assertEqual(result.shape, x.shape)


if __name__ == "__main__":
    run_tests()
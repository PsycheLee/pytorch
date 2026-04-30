"""
Add validation cases for torch.fx.proxy.ParameterProxy API:

1. test/test_fx.py from PyTorch community lacks direct test cases for ParameterProxy:
   - ParameterProxy.__init__
   - ParameterProxy.__repr__
   - ParameterProxy.shape
   - ParameterProxy.size
   - ParameterProxy.dim
   - ParameterProxy.ndim
   - ParameterProxy.numel
   - ParameterProxy.nelement

2. This file validates the core functionality of ParameterProxy.
"""

import os

import torch
import torch_npu

from torch.fx import Tracer, symbolic_trace
from torch.fx.proxy import ParameterProxy, Proxy
from torch.testing._internal.common_utils import TestCase, run_tests


TEST_DEVICE = os.environ.get("TEST_DEVICE", "npu")


class TestParameterProxyInit(TestCase):
    """Test torch.fx.proxy.ParameterProxy.__init__ method."""

    def test_init_with_valid_parameter(self):
        """Verify ParameterProxy can be initialized with a valid Parameter."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3, 4, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy = ParameterProxy(tracer, node, "param", mod.param)
        self.assertIsInstance(param_proxy, Proxy)
        self.assertIsInstance(param_proxy, ParameterProxy)
        self.assertTrue(param_proxy.param is mod.param)
        self.assertEqual(param_proxy.name, "param")

    def test_init_with_non_parameter_raises(self):
        """Verify ParameterProxy raises AssertionError for non-Parameter input."""
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        tracer = Tracer()

        non_param_tensor = torch.randn(3, 4, device=TEST_DEVICE)

        with self.assertRaises(AssertionError):
            ParameterProxy(tracer, node, "tensor", non_param_tensor)


class TestParameterProxyRepr(TestCase):
    """Test torch.fx.proxy.ParameterProxy.__repr__ method."""

    def test_repr_format(self):
        """Verify __repr__ returns expected format string."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(2, 3, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy = ParameterProxy(tracer, node, "weight", mod.weight)
        expected_repr = "ParameterProxy(weight)"
        self.assertEqual(repr(param_proxy), expected_repr)


class TestParameterProxyShape(TestCase):
    """Test torch.fx.proxy.ParameterProxy.shape property."""

    def test_shape_property(self):
        """Verify shape property returns the underlying parameter's shape."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3, 4, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy = ParameterProxy(tracer, node, "param", mod.param)
        self.assertEqual(param_proxy.shape, mod.param.shape)
        self.assertEqual(param_proxy.shape, torch.Size([3, 4]))


class TestParameterProxySize(TestCase):
    """Test torch.fx.proxy.ParameterProxy.size method."""

    def test_size_method(self):
        """Verify size method returns the underlying parameter's size."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(5, 6, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy = ParameterProxy(tracer, node, "param", mod.param)
        self.assertEqual(param_proxy.size(), mod.param.size())
        self.assertEqual(param_proxy.size(), torch.Size([5, 6]))


class TestParameterProxyDim(TestCase):
    """Test torch.fx.proxy.ParameterProxy.dim method."""

    def test_dim_method(self):
        """Verify dim method returns the underlying parameter's dimension."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param_2d = torch.nn.Parameter(torch.randn(3, 4, device=TEST_DEVICE))
                self.param_3d = torch.nn.Parameter(torch.randn(2, 3, 4, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy_2d = ParameterProxy(tracer, node, "param_2d", mod.param_2d)
        self.assertEqual(param_proxy_2d.dim(), 2)

        param_proxy_3d = ParameterProxy(tracer, node, "param_3d", mod.param_3d)
        self.assertEqual(param_proxy_3d.dim(), 3)


class TestParameterProxyNdim(TestCase):
    """Test torch.fx.proxy.ParameterProxy.ndim property."""

    def test_ndim_property(self):
        """Verify ndim property returns the underlying parameter's ndim."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param_2d = torch.nn.Parameter(torch.randn(3, 4, device=TEST_DEVICE))
                self.param_4d = torch.nn.Parameter(torch.randn(2, 3, 4, 5, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy_2d = ParameterProxy(tracer, node, "param_2d", mod.param_2d)
        self.assertEqual(param_proxy_2d.ndim, 2)

        param_proxy_4d = ParameterProxy(tracer, node, "param_4d", mod.param_4d)
        self.assertEqual(param_proxy_4d.ndim, 4)


class TestParameterProxyNumel(TestCase):
    """Test torch.fx.proxy.ParameterProxy.numel method."""

    def test_numel_method(self):
        """Verify numel method returns the underlying parameter's numel."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3, 4, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy = ParameterProxy(tracer, node, "param", mod.param)
        self.assertEqual(param_proxy.numel(), mod.param.numel())
        self.assertEqual(param_proxy.numel(), 12)


class TestParameterProxyNelement(TestCase):
    """Test torch.fx.proxy.ParameterProxy.nelement method."""

    def test_nelement_method(self):
        """Verify nelement method returns the underlying parameter's nelement."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3, 4, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy = ParameterProxy(tracer, node, "param", mod.param)
        self.assertEqual(param_proxy.nelement(), mod.param.nelement())
        self.assertEqual(param_proxy.nelement(), 12)

    def test_nelement_equals_numel(self):
        """Verify nelement returns same value as numel."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(2, 3, 4, device=TEST_DEVICE))

            def forward(self, x):
                return x

        mod = MyModule()
        tracer = Tracer()
        tracer.root = mod

        graph = torch.fx.Graph()
        node = graph.placeholder("x")

        param_proxy = ParameterProxy(tracer, node, "param", mod.param)
        self.assertEqual(param_proxy.nelement(), param_proxy.numel())


if __name__ == "__main__":
    run_tests()


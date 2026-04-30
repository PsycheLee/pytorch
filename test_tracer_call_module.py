# Owner(s): ["module: fx"]

import unittest
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.fx
from torch.fx import Tracer, GraphModule, Node
from torch.testing._internal.common_utils import TestCase, run_tests


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(8, 2)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class NestedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
        )
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        x = self.block(x)
        x = self.head(x)
        return x


class TestTracerCallModule(TestCase):
    """Tests for torch.fx.Tracer and Tracer.call_module functionality."""

    def test_tracer_basic_trace(self):
        """Test that Tracer can trace a simple model and produce a valid graph."""
        model = SimpleModel()
        tracer = Tracer()
        graph = tracer.trace(model)
        gm = GraphModule(model, graph)

        inp = torch.randn(2, 4)
        expected = model(inp)
        actual = gm(inp)
        self.assertTrue(torch.allclose(expected, actual))

    def test_tracer_call_module_nodes(self):
        """Test that call_module nodes are created for leaf modules."""
        model = SimpleModel()
        tracer = Tracer()
        graph = tracer.trace(model)

        call_module_nodes = [n for n in graph.nodes if n.op == "call_module"]
        targets = [n.target for n in call_module_nodes]

        self.assertIn("linear1", targets)
        self.assertIn("relu", targets)
        self.assertIn("linear2", targets)
        self.assertEqual(len(call_module_nodes), 3)

    def test_tracer_nested_model_call_module(self):
        """Test call_module nodes for a model with nested Sequential."""
        model = NestedModel()
        tracer = Tracer()
        graph = tracer.trace(model)

        call_module_nodes = [n for n in graph.nodes if n.op == "call_module"]
        targets = [n.target for n in call_module_nodes]

        self.assertIn("block.0", targets)
        self.assertIn("block.1", targets)
        self.assertIn("block.2", targets)
        self.assertIn("head", targets)

    def test_custom_tracer_override_call_module(self):
        """Test overriding call_module in a custom Tracer subclass."""
        call_log = []

        class LoggingTracer(Tracer):
            def call_module(self, m, forward, args, kwargs):
                call_log.append(type(m).__name__)
                return super().call_module(m, forward, args, kwargs)

        model = SimpleModel()
        tracer = LoggingTracer()
        graph = tracer.trace(model)
        gm = GraphModule(model, graph)

        inp = torch.randn(2, 4)
        expected = model(inp)
        actual = gm(inp)
        self.assertTrue(torch.allclose(expected, actual))

        self.assertIn("Linear", call_log)
        self.assertIn("ReLU", call_log)

    def test_tracer_call_module_is_leaf_module(self):
        """Test that is_leaf_module controls which modules get call_module nodes."""

        class CustomTracer(Tracer):
            def is_leaf_module(self, m, qualname):
                if isinstance(m, nn.Sequential):
                    return True
                return super().is_leaf_module(m, qualname)

        model = NestedModel()
        tracer = CustomTracer()
        graph = tracer.trace(model)

        call_module_nodes = [n for n in graph.nodes if n.op == "call_module"]
        targets = [n.target for n in call_module_nodes]

        self.assertIn("block", targets)
        self.assertIn("head", targets)
        self.assertNotIn("block.0", targets)
        self.assertNotIn("block.1", targets)

    def test_tracer_call_module_preserves_method_after_trace(self):
        """Test that Tracer.call_module is not mutated after tracing."""
        tracer = Tracer()
        orig_call_module = tracer.call_module
        model = SimpleModel()
        tracer.trace(model)
        self.assertEqual(orig_call_module, tracer.call_module)

    def test_tracer_graph_module_functional_equivalence(self):
        """Test that traced GraphModule produces same output as original model."""
        model = NestedModel()
        tracer = Tracer()
        graph = tracer.trace(model)
        gm = GraphModule(model, graph)

        for _ in range(3):
            inp = torch.randn(4, 4)
            expected = model(inp)
            actual = gm(inp)
            self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_tracer_call_module_node_args(self):
        """Test that call_module nodes have correct argument structure."""
        model = SimpleModel()
        tracer = Tracer()
        graph = tracer.trace(model)

        call_module_nodes = [n for n in graph.nodes if n.op == "call_module"]
        for node in call_module_nodes:
            self.assertEqual(len(node.args), 1)
            self.assertIsInstance(node.args[0], Node)

    def test_tracer_with_shared_module(self):
        """Test tracing a model where the same module is used multiple times."""

        class SharedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.linear(x))
                x = self.relu(self.linear(x))
                return x

        model = SharedModel()
        tracer = Tracer()
        graph = tracer.trace(model)
        gm = GraphModule(model, graph)

        inp = torch.randn(2, 4)
        expected = model(inp)
        actual = gm(inp)
        self.assertTrue(torch.allclose(expected, actual))

        call_module_nodes = [n for n in graph.nodes if n.op == "call_module"]
        linear_nodes = [n for n in call_module_nodes if n.target == "linear"]
        relu_nodes = [n for n in call_module_nodes if n.target == "relu"]
        self.assertEqual(len(linear_nodes), 2)
        self.assertEqual(len(relu_nodes), 2)


if __name__ == "__main__":
    run_tests()

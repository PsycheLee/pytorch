"""
Add validation cases for torch.fx.Node.stack_trace API on NPU:

1. test/test_fx.py from PyTorch community lacks direct test cases for:
    - torch.fx.Node.stack_trace (property getter)
    - torch.fx.Node.stack_trace (property setter)

2. This file validates the core functionality of torch.fx.Node.stack_trace
   on NPU environment, including default value, trace recording, source
   code reference, getter/setter, GraphModule preservation, and format.
"""
import torch
import torch.fx
from torch.testing._internal.common_utils import run_tests, TestCase


class SimpleModule(torch.nn.Module):

    def forward(self, a, b):
        c = a + b
        d = c * a
        return d


def helper_mul(a, b):
    return a * b


class ModuleWithHelper(torch.nn.Module):

    def forward(self, a, b):
        c = a + b
        c = helper_mul(a, c)
        return c


class LinearModule(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, x):
        x = self.linear(x)
        x = torch.relu(x)
        return x


class TestFxNodeStackTrace(TestCase):

    def test_stack_trace_default_none(self):
        tracer = torch.fx.Tracer()
        graph = tracer.trace(SimpleModule())
        for node in graph.nodes:
            self.assertIsNone(node.stack_trace)

    def test_stack_trace_recorded(self):
        tracer = torch.fx.Tracer()
        tracer.record_stack_traces = True
        graph = tracer.trace(SimpleModule())

        op_nodes = [n for n in graph.nodes if n.op not in ("placeholder", "output")]
        for node in op_nodes:
            self.assertIsNotNone(node.stack_trace)
            self.assertIsInstance(node.stack_trace, str)

    def test_stack_trace_contains_source(self):
        tracer = torch.fx.Tracer()
        tracer.record_stack_traces = True
        graph = tracer.trace(ModuleWithHelper())

        traces = "\n".join(
            [node.meta.get("stack_trace", "") for node in graph.nodes]
        )
        self.assertIn("c = a + b", traces)
        self.assertIn("c = helper_mul(a, c)", traces)
        self.assertIn("return a * b", traces)

    def test_stack_trace_setter(self):
        tracer = torch.fx.Tracer()
        graph = tracer.trace(SimpleModule())

        node = next(n for n in graph.nodes if n.op not in ("placeholder", "output"))
        self.assertIsNone(node.stack_trace)

        node.stack_trace = "custom_trace_info"
        self.assertEqual(node.stack_trace, "custom_trace_info")

        node.stack_trace = None
        self.assertIsNone(node.stack_trace)

    def test_stack_trace_preserved_in_graph_module(self):
        tracer = torch.fx.Tracer()
        tracer.record_stack_traces = True
        graph = tracer.trace(LinearModule())

        gm = torch.fx.GraphModule(tracer.root, graph)

        op_nodes = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
        self.assertGreater(len(op_nodes), 0)
        for node in op_nodes:
            self.assertIsNotNone(node.stack_trace)
            self.assertIsInstance(node.stack_trace, str)

    def test_stack_trace_is_multiline_string(self):
        tracer = torch.fx.Tracer()
        tracer.record_stack_traces = True
        graph = tracer.trace(SimpleModule())

        for node in graph.nodes:
            trace = node.stack_trace
            if trace:
                lines = trace.strip().split("\n")
                self.assertGreater(len(lines), 1)
                has_file_ref = any("File " in line for line in lines)
                self.assertTrue(has_file_ref)


if __name__ == "__main__":
    run_tests()

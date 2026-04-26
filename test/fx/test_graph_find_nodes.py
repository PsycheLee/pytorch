# Owner(s): ["module: fx"]

import operator

import torch
import torch.fx

from torch.testing._internal.common_utils import TestCase, run_tests


class TestGraphFindNodes(TestCase):
    def test_find_nodes_call_function(self):
        """
        Tests that find_nodes can locate call_function nodes by target (operator).
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                a = x + 1
                b = x * 2
                c = x - 1
                return c

        traced = torch.fx.symbolic_trace(TestModule())

        nodes = list(traced.graph.find_nodes(op="call_function", target=operator.add))
        self.assertEqual(len(nodes), 1)

        nodes = list(traced.graph.find_nodes(op="call_function", target=operator.mul))
        self.assertEqual(len(nodes), 1)

        nodes = list(traced.graph.find_nodes(op="call_function", target=operator.sub))
        self.assertEqual(len(nodes), 1)

    def test_find_nodes_call_function_sort(self):
        """
        Tests that find_nodes returns nodes in graph order when sort=True.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                a = x + 1
                b = x + 2
                c = x + 3
                return a + b + c

        traced = torch.fx.symbolic_trace(TestModule())

        nodes_ordered = list(traced.graph.find_nodes(
            op="call_function",
            target=operator.add,
            sort=True
        ))
        self.assertEqual(len(nodes_ordered), 5)

    def test_find_nodes_op_filter(self):
        """
        Tests that find_nodes filters by op type correctly.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                a = x + 1
                return a

        traced = torch.fx.symbolic_trace(TestModule())

        placeholders = list(traced.graph.find_nodes(op="placeholder"))
        self.assertEqual(len(placeholders), 1)
        self.assertEqual(placeholders[0].op, "placeholder")

        call_functions = list(traced.graph.find_nodes(
            op="call_function", target=operator.add))
        self.assertEqual(len(call_functions), 1)
        self.assertEqual(call_functions[0].op, "call_function")

        outputs = list(traced.graph.find_nodes(op="output"))
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].op, "output")

    def test_find_nodes_no_match(self):
        """
        Tests that find_nodes returns empty when no nodes match.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return x + 1

        traced = torch.fx.symbolic_trace(TestModule())

        nodes = list(traced.graph.find_nodes(op="call_function", target=operator.truediv))
        self.assertEqual(len(nodes), 0)

    def test_find_nodes_multiple_targets(self):
        """
        Tests find_nodes with multiple different targets.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                a = x + 1
                b = x * 2
                c = a + b
                return c

        traced = torch.fx.symbolic_trace(TestModule())

        add_nodes = list(traced.graph.find_nodes(op="call_function", target=operator.add))
        self.assertEqual(len(add_nodes), 2)

        mul_nodes = list(traced.graph.find_nodes(op="call_function", target=operator.mul))
        self.assertEqual(len(mul_nodes), 1)

    def test_find_nodes_output(self):
        """
        Tests that find_nodes can locate output node.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return x + 1

        traced = torch.fx.symbolic_trace(TestModule())

        outputs = list(traced.graph.find_nodes(op="output"))
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].op, "output")

    def test_find_nodes_multiple_operators(self):
        """
        Tests find_nodes with more complex graph.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x, y):
                a = x + y
                b = x * y
                return a + b

        traced = torch.fx.symbolic_trace(TestModule())

        add_nodes = list(traced.graph.find_nodes(op="call_function", target=operator.add))
        self.assertEqual(len(add_nodes), 2)

        mul_nodes = list(traced.graph.find_nodes(op="call_function", target=operator.mul))
        self.assertEqual(len(mul_nodes), 1)


if __name__ == "__main__":
    run_tests()(torch_npu)
    
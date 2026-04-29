"""
Add validation cases for torch.fx.Node APIs:

1. PyTorch community lacks sufficient test cases for these APIs:
    - torch.fx.Node.update_arg

2. This file validates the core functionality of these APIs
   on NPU environment.
"""
import operator

import torch
import torch.fx
from torch.testing._internal.common_utils import run_tests, TestCase


def _create_graph_with_add():
    graph = torch.fx.Graph()
    x = graph.create_node("placeholder", "x")
    y = graph.create_node("placeholder", "y")
    add_node = graph.create_node("call_function", target=operator.add, args=(x, y))
    graph.output(add_node)
    return graph, x, y, add_node


class TestNodeUpdateArgBasic(TestCase):

    def test_update_arg_changes_value(self):
        graph, x, y, add_node = _create_graph_with_add()
        self.assertEqual(add_node.args[0], x)
        add_node.update_arg(0, y)
        self.assertEqual(add_node.args[0], y)

    def test_update_arg_second_position(self):
        graph, x, y, add_node = _create_graph_with_add()
        self.assertEqual(add_node.args[1], y)
        add_node.update_arg(1, x)
        self.assertEqual(add_node.args[1], x)

    def test_update_arg_preserves_other_args(self):
        graph, x, y, add_node = _create_graph_with_add()
        z = graph.create_node("placeholder", "z")
        add_node.update_arg(0, z)
        self.assertEqual(add_node.args[0], z)
        self.assertEqual(add_node.args[1], y)

    def test_update_arg_returns_none(self):
        graph, x, y, add_node = _create_graph_with_add()
        result = add_node.update_arg(0, y)
        self.assertIsNone(result)

    def test_update_arg_args_is_tuple(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(0, y)
        self.assertIsInstance(add_node.args, tuple)


class TestNodeUpdateArgTypes(TestCase):

    def test_update_arg_to_int(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(1, 42)
        self.assertEqual(add_node.args[1], 42)

    def test_update_arg_to_float(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(1, 3.14)
        self.assertEqual(add_node.args[1], 3.14)

    def test_update_arg_to_string(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(1, "constant")
        self.assertEqual(add_node.args[1], "constant")

    def test_update_arg_to_none(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(1, None)
        self.assertIsNone(add_node.args[1])

    def test_update_arg_to_another_node(self):
        graph, x, y, add_node = _create_graph_with_add()
        z = graph.create_node("placeholder", "z")
        add_node.update_arg(0, z)
        self.assertIs(add_node.args[0], z)

    def test_update_arg_to_tuple(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(0, (1, 2, 3))
        self.assertEqual(add_node.args[0], (1, 2, 3))

    def test_update_arg_to_bool(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(1, True)
        self.assertTrue(add_node.args[1])


class TestNodeUpdateArgUsersTracking(TestCase):

    def test_update_arg_updates_users(self):
        graph, x, y, add_node = _create_graph_with_add()
        self.assertIn(add_node, x.users)
        self.assertIn(add_node, y.users)
        z = graph.create_node("placeholder", "z")
        add_node.update_arg(0, z)
        self.assertNotIn(add_node, x.users)
        self.assertIn(add_node, z.users)
        self.assertIn(add_node, y.users)

    def test_update_arg_node_still_in_users_if_referenced_elsewhere(self):
        graph = torch.fx.Graph()
        x = graph.create_node("placeholder", "x")
        add_node = graph.create_node(
            "call_function", target=operator.add, args=(x, x)
        )
        graph.output(add_node)
        self.assertIn(add_node, x.users)
        y = graph.create_node("placeholder", "y")
        add_node.update_arg(0, y)
        self.assertIn(add_node, x.users)

    def test_update_arg_input_nodes(self):
        graph, x, y, add_node = _create_graph_with_add()
        z = graph.create_node("placeholder", "z")
        add_node.update_arg(0, z)
        input_nodes = add_node.all_input_nodes
        self.assertIn(z, input_nodes)
        self.assertIn(y, input_nodes)
        self.assertNotIn(x, input_nodes)

    def test_update_arg_to_constant_removes_node_user(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(0, 100)
        self.assertNotIn(add_node, x.users)
        self.assertIn(add_node, y.users)


class TestNodeUpdateArgSequential(TestCase):

    def test_multiple_updates_same_index(self):
        graph, x, y, add_node = _create_graph_with_add()
        z = graph.create_node("placeholder", "z")
        add_node.update_arg(0, y)
        self.assertEqual(add_node.args[0], y)
        add_node.update_arg(0, z)
        self.assertEqual(add_node.args[0], z)
        add_node.update_arg(0, x)
        self.assertEqual(add_node.args[0], x)

    def test_update_all_args_sequentially(self):
        graph, x, y, add_node = _create_graph_with_add()
        z = graph.create_node("placeholder", "z")
        w = graph.create_node("placeholder", "w")
        add_node.update_arg(0, z)
        add_node.update_arg(1, w)
        self.assertEqual(add_node.args, (z, w))

    def test_swap_args(self):
        graph, x, y, add_node = _create_graph_with_add()
        add_node.update_arg(0, y)
        add_node.update_arg(1, x)
        self.assertEqual(add_node.args[0], y)
        self.assertEqual(add_node.args[1], x)


class TestNodeUpdateArgBoundary(TestCase):

    def test_update_single_arg(self):
        graph = torch.fx.Graph()
        x = graph.create_node("placeholder", "x")
        relu_node = graph.create_node(
            "call_function", target=torch.relu, args=(x,)
        )
        graph.output(relu_node)
        y = graph.create_node("placeholder", "y")
        relu_node.update_arg(0, y)
        self.assertEqual(relu_node.args[0], y)
        self.assertEqual(len(relu_node.args), 1)

    def test_update_last_arg_in_multi_arg(self):
        graph = torch.fx.Graph()
        x = graph.create_node("placeholder", "x")
        y = graph.create_node("placeholder", "y")
        z = graph.create_node("placeholder", "z")
        node = graph.create_node(
            "call_function", target=torch.addmm, args=(x, y, z)
        )
        graph.output(node)
        w = graph.create_node("placeholder", "w")
        node.update_arg(2, w)
        self.assertEqual(node.args[2], w)
        self.assertEqual(node.args[0], x)
        self.assertEqual(node.args[1], y)

    def test_update_first_arg_in_multi_arg(self):
        graph = torch.fx.Graph()
        x = graph.create_node("placeholder", "x")
        y = graph.create_node("placeholder", "y")
        z = graph.create_node("placeholder", "z")
        node = graph.create_node(
            "call_function", target=torch.addmm, args=(x, y, z)
        )
        graph.output(node)
        w = graph.create_node("placeholder", "w")
        node.update_arg(0, w)
        self.assertEqual(node.args[0], w)
        self.assertEqual(node.args[1], y)
        self.assertEqual(node.args[2], z)

    def test_update_arg_out_of_range_raises(self):
        graph, x, y, add_node = _create_graph_with_add()
        with self.assertRaises(IndexError):
            add_node.update_arg(10, x)


if __name__ == "__main__":
    run_tests()

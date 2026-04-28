"""
Add validation cases for torch.fx.Node.update_kwarg API:

1. PyTorch community lacks sufficient test cases for this API:
    - torch.fx.Node.update_kwarg

2. This file validates the core functionality of update_kwarg
   on NPU environment.
"""
import torch
import torch.fx
from torch.testing._internal.common_utils import run_tests, TestCase


class SimpleModule(torch.nn.Module):

    def forward(self, x, y):
        return torch.relu(x) + y


class TestNodeUpdateKwarg(TestCase):

    def _create_graph_with_kwargs(self):
        graph = torch.fx.Graph()
        x = graph.create_node('placeholder', 'x')
        y = graph.create_node('placeholder', 'y')
        relu_node = graph.create_node(
            'call_function', target=torch.relu, kwargs={'input': x}
        )
        output = graph.output(relu_node)
        return graph, x, y, relu_node, output

    def test_update_existing_kwarg(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()
        self.assertIs(relu_node.kwargs['input'], x)

        relu_node.update_kwarg('input', y)
        self.assertIs(relu_node.kwargs['input'], y)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp_x, inp_y = torch.randn(3, 3), torch.randn(3, 3)
        self.assertEqual(gm(inp_x, inp_y), torch.relu(inp_y))

    def test_add_new_kwarg(self):
        graph = torch.fx.Graph()
        x = graph.create_node('placeholder', 'x')
        node = graph.create_node(
            'call_function', target=torch.relu, kwargs={'input': x}
        )
        self.assertNotIn('extra_key', node.kwargs)

        node.update_kwarg('extra_key', 42)
        self.assertIn('extra_key', node.kwargs)
        self.assertEqual(node.kwargs['extra_key'], 42)

    def test_update_kwarg_preserves_other_kwargs(self):
        graph = torch.fx.Graph()
        x = graph.create_node('placeholder', 'x')
        node = graph.create_node(
            'call_function', target=torch.add,
            kwargs={'input': x, 'other': x, 'alpha': 1}
        )
        self.assertEqual(node.kwargs['alpha'], 1)

        node.update_kwarg('alpha', 2)
        self.assertEqual(node.kwargs['alpha'], 2)
        self.assertIs(node.kwargs['input'], x)
        self.assertIs(node.kwargs['other'], x)

    def test_update_kwarg_with_scalar(self):
        graph = torch.fx.Graph()
        x = graph.create_node('placeholder', 'x')
        node = graph.create_node(
            'call_function', target=torch.relu, kwargs={'input': x}
        )

        node.update_kwarg('input', 3.14)
        self.assertEqual(node.kwargs['input'], 3.14)

    def test_update_kwarg_updates_users(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()
        self.assertIn(relu_node, x.users)
        self.assertNotIn(relu_node, y.users)

        relu_node.update_kwarg('input', y)
        self.assertIn(relu_node, y.users)
        self.assertNotIn(relu_node, x.users)

    def test_update_kwarg_updates_input_nodes(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()
        self.assertIn(x, relu_node.all_input_nodes)

        relu_node.update_kwarg('input', y)
        self.assertIn(y, relu_node.all_input_nodes)
        self.assertNotIn(x, relu_node.all_input_nodes)

    def test_update_kwarg_multiple_times(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()

        relu_node.update_kwarg('input', y)
        self.assertIs(relu_node.kwargs['input'], y)

        relu_node.update_kwarg('input', x)
        self.assertIs(relu_node.kwargs['input'], x)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp_x, inp_y = torch.randn(3, 3), torch.randn(3, 3)
        self.assertEqual(gm(inp_x, inp_y), torch.relu(inp_x))

    def test_update_kwarg_node_to_none(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()

        relu_node.update_kwarg('input', None)
        self.assertIsNone(relu_node.kwargs['input'])
        self.assertNotIn(relu_node, x.users)


if __name__ == "__main__":
    run_tests()

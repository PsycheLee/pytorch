"""
Add validation cases for torch.fx.Node.update_kwarg API:

1. PyTorch community test cases for this API only run on CPU,
   lacking NPU device verification:
    - torch.fx.Node.update_kwarg

2. This file validates the core functionality of update_kwarg
   on NPU environment, including graph execution with NPU tensors.
"""
import unittest
import torch
import torch.fx
import torch_npu
import torch_npu.testing
from torch.testing._internal.common_utils import run_tests, TestCase


class SimpleModule(torch.nn.Module):

    def forward(self, x, y):
        return torch.relu(x) + y


DEVICE = "npu" if torch_npu.npu.is_available() else "cpu"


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

    def test_update_existing_kwarg_cpu(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()
        self.assertIs(relu_node.kwargs['input'], x)

        relu_node.update_kwarg('input', y)
        self.assertIs(relu_node.kwargs['input'], y)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp_x, inp_y = torch.randn(3, 3), torch.randn(3, 3)
        self.assertEqual(gm(inp_x, inp_y), torch.relu(inp_y))

    @unittest.skipIf(not torch_npu.npu.is_available(), "NPU not available")
    def test_update_existing_kwarg_npu(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()
        relu_node.update_kwarg('input', y)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp_x = torch.randn(3, 3, device="npu")
        inp_y = torch.randn(3, 3, device="npu")
        result = gm(inp_x, inp_y)
        expected = torch.relu(inp_y)
        self.assertEqual(result, expected)
        self.assertEqual(result.device.type, "npu")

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

    @unittest.skipIf(not torch_npu.npu.is_available(), "NPU not available")
    def test_update_kwarg_preserves_other_kwargs_npu(self):
        graph = torch.fx.Graph()
        x = graph.create_node('placeholder', 'x')
        node = graph.create_node(
            'call_function', target=torch.add,
            kwargs={'input': x, 'other': x, 'alpha': 1}
        )
        node.update_kwarg('alpha', 2)
        graph.output(node)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp = torch.randn(4, 4, device="npu")
        result = gm(inp)
        expected = torch.add(inp, inp, alpha=2)
        self.assertEqual(result, expected)
        self.assertEqual(result.device.type, "npu")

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

    def test_update_kwarg_multiple_times_cpu(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()

        relu_node.update_kwarg('input', y)
        self.assertIs(relu_node.kwargs['input'], y)

        relu_node.update_kwarg('input', x)
        self.assertIs(relu_node.kwargs['input'], x)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp_x, inp_y = torch.randn(3, 3), torch.randn(3, 3)
        self.assertEqual(gm(inp_x, inp_y), torch.relu(inp_x))

    @unittest.skipIf(not torch_npu.npu.is_available(), "NPU not available")
    def test_update_kwarg_multiple_times_npu(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()

        relu_node.update_kwarg('input', y)
        relu_node.update_kwarg('input', x)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp_x = torch.randn(3, 3, device="npu")
        inp_y = torch.randn(3, 3, device="npu")
        result = gm(inp_x, inp_y)
        expected = torch.relu(inp_x)
        self.assertEqual(result, expected)
        self.assertEqual(result.device.type, "npu")

    def test_update_kwarg_node_to_none(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()

        relu_node.update_kwarg('input', None)
        self.assertIsNone(relu_node.kwargs['input'])
        self.assertNotIn(relu_node, x.users)

    @unittest.skipIf(not torch_npu.npu.is_available(), "NPU not available")
    def test_update_kwarg_traced_module_npu(self):
        module = SimpleModule()
        traced = torch.fx.symbolic_trace(module)

        for node in traced.graph.nodes:
            if node.op == 'call_function' and node.target == torch.relu:
                relu_node = node
                break

        inp_x = torch.randn(4, 4, device="npu")
        inp_y = torch.randn(4, 4, device="npu")
        result_before = traced(inp_x, inp_y)
        expected_before = torch.relu(inp_x) + inp_y
        self.assertEqual(result_before, expected_before)
        self.assertEqual(result_before.device.type, "npu")

    @unittest.skipIf(not torch_npu.npu.is_available(), "NPU not available")
    def test_update_kwarg_graph_execution_npu(self):
        graph = torch.fx.Graph()
        x = graph.create_node('placeholder', 'x')
        y = graph.create_node('placeholder', 'y')
        add_node = graph.create_node(
            'call_function', target=torch.add,
            kwargs={'input': x, 'other': y}
        )
        relu_node = graph.create_node(
            'call_function', target=torch.relu, kwargs={'input': add_node}
        )
        output = graph.output(relu_node)

        add_node.update_kwarg('other', x)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        inp_x = torch.randn(5, 5, device="npu")
        inp_y = torch.randn(5, 5, device="npu")
        result = gm(inp_x, inp_y)
        expected = torch.relu(torch.add(inp_x, inp_x))
        self.assertEqual(result, expected)
        self.assertEqual(result.device.type, "npu")

    @unittest.skipIf(not torch_npu.npu.is_available(), "NPU not available")
    def test_update_kwarg_npu_cpu_consistency(self):
        graph, x, y, relu_node, output = self._create_graph_with_kwargs()
        relu_node.update_kwarg('input', y)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)

        cpu_x, cpu_y = torch.randn(3, 3), torch.randn(3, 3)
        cpu_result = gm(cpu_x, cpu_y)

        npu_x, npu_y = cpu_x.to("npu"), cpu_y.to("npu")
        npu_result = gm(npu_x, npu_y)

        self.assertEqual(cpu_result, npu_result.cpu())


if __name__ == "__main__":
    run_tests()

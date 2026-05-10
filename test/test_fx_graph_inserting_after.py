# Owner(s): ["module: fx"]

import torch_npu
from torch_npu.testing.testcase import run_tests, TestCase

import torch
from torch.fx import GraphModule


class TestFXGraphInsertingAfter(TestCase):
    def test_graph_inserting_after(self):
        self.assertTrue(torch_npu.npu.is_available())

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        neg = graph.call_function(torch.neg, (x,))

        with graph.inserting_after(neg):
            relu = graph.call_function(torch.relu, (neg,))

        graph.output(relu)
        graph.lint()

        nodes = list(graph.nodes)
        self.assertEqual(nodes.index(relu), nodes.index(neg) + 1)

        gm = GraphModule(torch.nn.Module(), graph)
        inp = torch.randn(2, 3).npu()
        out = gm(inp)

        self.assertEqual(out, torch.relu(torch.neg(inp)))
        self.assertEqual(out.device.type, "npu")


if __name__ == "__main__":
    run_tests()

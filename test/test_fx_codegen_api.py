# Owner(s): ["module: fx"]

import torch
from torch.fx import symbolic_trace
from torch.fx.graph import CodeGen, PythonCode
from torch.testing._internal.common_utils import TestCase, run_tests


class TestFXCodegenAPI(TestCase):

    def test_graph_python_code_returns_python_code(self):
        def fn(x, y):
            return torch.relu(x + y)

        graph_module = symbolic_trace(fn)
        code = graph_module.graph.python_code("self")

        self.assertIsInstance(code, PythonCode)
        self.assertTrue(hasattr(code, "src"))
        self.assertTrue(hasattr(code, "globals"))
        self.assertIn("def forward", code.src)
        self.assertIsInstance(code.globals, dict)

    def test_graph_set_codegen(self):
        class ListCodeGen(CodeGen):

            def gen_fn_def(self, free_vars, maybe_return_annotation):
                return f"""def forward(self, args_list){maybe_return_annotation}:
    {", ".join(free_vars)} = args_list"""

            def process_inputs(self, *inputs):
                assert len(inputs) == 1
                return inputs[0]

        def fn(x, y):
            return torch.relu(x + y)

        graph_module = symbolic_trace(fn)

        x = torch.randn(2, 3)
        y = torch.randn(2, 3)

        self.assertEqual(graph_module(x, y), fn(x, y))

        graph_module.graph.set_codegen(ListCodeGen())
        graph_module.recompile()

        self.assertEqual(graph_module([x, y]), fn(x, y))


if __name__ == "__main__":
    run_tests()

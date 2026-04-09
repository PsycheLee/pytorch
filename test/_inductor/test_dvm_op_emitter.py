import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv, constrain_range
from torch.utils._sympy.numbers import int_oo


def _load_op_emitter_functions(*function_names):
    repo_root = Path(__file__).resolve().parents[2]
    module_path = repo_root / "torch_npu" / "_inductor" / "dvm" / "op_emitter.py"
    source = module_path.read_text()
    module_ast = ast.parse(source)

    function_nodes = [
        node
        for node in module_ast.body
        if isinstance(node, ast.FunctionDef) and node.name in function_names
    ]
    function_module = ast.Module(body=function_nodes, type_ignores=[])
    ast.fix_missing_locations(function_module)

    namespace = {"torch": torch, "aten": torch.ops.aten, "int_oo": int_oo}
    exec(compile(function_module, str(module_path), "exec"), namespace)
    return {name: namespace[name] for name in function_names}


_FUNCTIONS = _load_op_emitter_functions(
    "_is_last2_transpose_tensor",
    "_get_symint_upper_bound",
    "mm_rule",
)
_is_last2_transpose_tensor = _FUNCTIONS["_is_last2_transpose_tensor"]
_get_symint_upper_bound = _FUNCTIONS["_get_symint_upper_bound"]
mm_rule = _FUNCTIONS["mm_rule"]


class TestDvmOpEmitter(unittest.TestCase):
    @staticmethod
    def _make_node(*, target=None, args=(), kwargs=None, val=None):
        return SimpleNamespace(
            target=target,
            args=args,
            kwargs={} if kwargs is None else kwargs,
            meta={"val": val},
        )

    def test_last2_transpose_tensor_rejects_contiguous_layout(self):
        with FakeTensorMode():
            self.assertFalse(_is_last2_transpose_tensor(torch.empty(4, 5)))
            self.assertFalse(_is_last2_transpose_tensor(torch.empty(1, 1).transpose(-1, -2)))
            self.assertFalse(
                _is_last2_transpose_tensor(torch.empty(2, 3, 1, 1).transpose(-1, -2))
            )

    def test_last2_transpose_tensor_accepts_noncontiguous_transpose(self):
        with FakeTensorMode():
            self.assertTrue(_is_last2_transpose_tensor(torch.empty(4, 5).transpose(-1, -2)))
            self.assertTrue(
                _is_last2_transpose_tensor(torch.empty(2, 3, 4, 5).transpose(-1, -2))
            )

    def test_get_symint_upper_bound(self):
        shape_env = ShapeEnv()
        bounded = shape_env.create_unbacked_symint()
        constrain_range(bounded, min=2, max=128)
        unbounded = shape_env.create_unbacked_symint()

        self.assertEqual(_get_symint_upper_bound(bounded), 128)
        self.assertIsNone(_get_symint_upper_bound(unbounded))

    def test_mm_rule_accepts_bounded_symint_inner_axis(self):
        shape_env = ShapeEnv()
        inner = shape_env.create_unbacked_symint()
        constrain_range(inner, min=2, max=128)

        with FakeTensorMode(shape_env=shape_env):
            lhs = self._make_node(val=torch.empty((512, inner), dtype=torch.float16))
            rhs = self._make_node(val=torch.empty((inner, 300), dtype=torch.float16))
            node = self._make_node(
                target=torch.ops.aten.mm.default,
                args=(lhs, rhs),
                val=torch.empty((512, 300), dtype=torch.float16),
            )

        self.assertTrue(mm_rule(node))

    def test_mm_rule_rejects_unbounded_or_oversized_symint_inner_axis(self):
        max_inner = ((1 << 16) - 1) - ((1 << 8) - 1)

        unbounded_env = ShapeEnv()
        unbounded_inner = unbounded_env.create_unbacked_symint()
        with FakeTensorMode(shape_env=unbounded_env):
            lhs = self._make_node(val=torch.empty((512, unbounded_inner), dtype=torch.float16))
            rhs = self._make_node(val=torch.empty((unbounded_inner, 300), dtype=torch.float16))
            node = self._make_node(
                target=torch.ops.aten.mm.default,
                args=(lhs, rhs),
                val=torch.empty((512, 300), dtype=torch.float16),
            )
        self.assertFalse(mm_rule(node))

        oversized_env = ShapeEnv()
        oversized_inner = oversized_env.create_unbacked_symint()
        constrain_range(oversized_inner, min=2, max=max_inner + 1)
        with FakeTensorMode(shape_env=oversized_env):
            lhs = self._make_node(val=torch.empty((512, oversized_inner), dtype=torch.float16))
            rhs = self._make_node(val=torch.empty((oversized_inner, 300), dtype=torch.float16))
            node = self._make_node(
                target=torch.ops.aten.mm.default,
                args=(lhs, rhs),
                val=torch.empty((512, 300), dtype=torch.float16),
            )
        self.assertFalse(mm_rule(node))


if __name__ == "__main__":
    unittest.main()

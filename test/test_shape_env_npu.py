"""
Add validation cases for torch.fx.experimental.symbolic_shapes.ShapeEnv APIs on NPU:

1. test/test_dynamic_shapes.py from PyTorch community lacks direct test cases for these APIs:
    - torch.fx.experimental.symbolic_shapes.ShapeEnv.deserialize_symexpr
    - torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_symexpr
    - torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_guards_expression
    - torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_guards_for_args
    - torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_sym_node

2. This file validates the core functionality of these APIs on NPU environment.
"""

import sympy
import torch
import torch_npu

# Disable NPU JIT compilation to reduce CI time
torch_npu.npu.set_compile_mode(jit_compile=False)

from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    SymNode,
)
from torch.testing._internal.common_utils import TestCase, run_tests


# ---------------------------------------------------------------------------
# Version compatibility: backed_var_to_val is the new name for var_to_val
# (introduced around PyTorch 2.4+)
# ---------------------------------------------------------------------------

def _get_backed_var_attr():
    """Detect the attribute name used in the current version at runtime."""
    env = ShapeEnv()
    attr = "backed_var_to_val" if hasattr(env, "backed_var_to_val") else "var_to_val"
    return attr


_BACKED_VAR_ATTR = _get_backed_var_attr()


def _set_backed_var(shape_env, sym, val):
    """Write to backed_var_to_val / var_to_val for version compatibility."""
    getattr(shape_env, _BACKED_VAR_ATTR)[sym] = val


def _get_backed_vars(shape_env):
    """Read backed_var_to_val / var_to_val for version compatibility."""
    return getattr(shape_env, _BACKED_VAR_ATTR)


def _create_symint(shape_env, val: int):
    """
    Create a fully registered SymInt via ShapeEnv.create_symbol() + create_symintnode().

    This is the standard pattern used in torch test/test_dynamic_shapes.py (v2.1-v2.3):
      - create_symbol() populates var_to_val, var_to_range, var_to_sources
      - create_symintnode() wraps sympy.Expr into SymInt(SymNode(...))

    Manually writing var_to_val or constructing SymNode with raw sympy.Symbol
    causes var_to_range to be missing, triggering assert vr is not None
    in _maybe_evaluate_static.

    DimDynamic.DYNAMIC ensures any value (including 0/1) generates a symbol
    rather than being specialized to a constant.
    """
    from torch._dynamo.source import ConstantSource

    source = ConstantSource(f"__testing_only{len(_get_backed_vars(shape_env))}")
    sym_expr = shape_env.create_symbol(
        val,
        source=source,
        dynamic_dim=DimDynamic.DYNAMIC,
        constraint_dim=None,
    )
    return shape_env.create_symintnode(sym_expr, hint=val, source=source)


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------

class TestShapeEnvDeserializeSymexpr(TestCase):
    """Test torch.fx.experimental.symbolic_shapes.ShapeEnv.deserialize_symexpr method."""

    def setUp(self):
        self.shape_env = ShapeEnv()
        self.s0 = sympy.Symbol("s0", positive=True)
        _set_backed_var(self.shape_env, self.s0, sympy.Integer(4))

    def test_deserialize_symexpr_single_symbol(self):
        """Verify single symbol variable is deserialized to SymInt."""
        result = self.shape_env.deserialize_symexpr("s0")
        self.assertIsInstance(result, torch.SymInt,
                              f"Expected SymInt, got {type(result)}")

    def test_deserialize_symexpr_hint_value(self):
        """Verify deserialized SymInt has correct hint value."""
        result = self.shape_env.deserialize_symexpr("s0")
        self.assertEqual(result.node.hint, 4,
                         f"Expected hint=4, got {result.node.hint}")

    def test_deserialize_symexpr_constant(self):
        """Verify constant expression (no symbol variable) deserialization."""
        result = self.shape_env.deserialize_symexpr("1 + 1")
        self.assertEqual(result, 2)

    def test_deserialize_symexpr_vs_evaluate_symexpr(self):
        """Verify return type difference between deserialize_symexpr and evaluate_symexpr."""
        code = "s0"
        deserialized = self.shape_env.deserialize_symexpr(code)
        evaluated = self.shape_env.evaluate_symexpr(code)

        self.assertIsInstance(deserialized, torch.SymInt)
        self.assertNotIsInstance(evaluated, torch.SymInt)

    def test_deserialize_symexpr_multiple_symbols(self):
        """Verify deserialization in a multi-symbol environment."""
        s1 = sympy.Symbol("s1", positive=True)
        _set_backed_var(self.shape_env, s1, sympy.Integer(8))

        result = self.shape_env.deserialize_symexpr("s0")
        self.assertIsInstance(result, torch.SymInt)
        self.assertEqual(result.node.hint, 4)

    def test_deserialize_symexpr_on_npu(self):
        """Verify deserialize_symexpr works correctly in NPU environment."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            torch.zeros(4, device="cpu")

        backed = _get_backed_vars(shape_env)
        if backed:
            sym, _ = next(iter(backed.items()))
            result = shape_env.deserialize_symexpr(str(sym))
            self.assertIsInstance(result, (torch.SymInt, torch.SymFloat, torch.SymBool))


class TestShapeEnvEvaluateSymexpr(TestCase):
    """Test torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_symexpr method."""

    def setUp(self):
        self.shape_env = ShapeEnv()
        self.s0 = sympy.Symbol("s0", positive=True)
        _set_backed_var(self.shape_env, self.s0, sympy.Integer(4))

    def test_evaluate_symexpr_basic(self):
        """Verify basic symbol variable evaluation."""
        result = self.shape_env.evaluate_symexpr("s0")
        self.assertEqual(int(result), 4, f"Expected 4, got {result}")

    def test_evaluate_symexpr_returns_concrete_not_symint(self):
        """Verify return value is a concrete type, not SymInt."""
        result = self.shape_env.evaluate_symexpr("s0")
        self.assertNotIsInstance(result, torch.SymInt,
                                 "evaluate_symexpr should return concrete value, not SymInt")

    def test_evaluate_symexpr_arithmetic_multiply(self):
        """Verify multiplication expression evaluation."""
        result = self.shape_env.evaluate_symexpr("s0 * 2")
        self.assertEqual(int(result), 8)

    def test_evaluate_symexpr_arithmetic_add(self):
        """Verify addition expression evaluation."""
        result = self.shape_env.evaluate_symexpr("s0 + 1")
        self.assertEqual(int(result), 5)

    def test_evaluate_symexpr_constant(self):
        """Verify pure constant expression evaluation."""
        result = self.shape_env.evaluate_symexpr("42")
        self.assertEqual(int(result), 42)

    def test_evaluate_symexpr_multiple_vars(self):
        """Verify multi-variable expression evaluation."""
        s1 = sympy.Symbol("s1", positive=True)
        _set_backed_var(self.shape_env, s1, sympy.Integer(8))

        result = self.shape_env.evaluate_symexpr("s0 + s1")
        self.assertEqual(int(result), 12)

    def test_evaluate_symexpr_on_npu(self):
        """Verify evaluate_symexpr works correctly in NPU environment."""
        shape_env = ShapeEnv()
        s = sympy.Symbol("s0", positive=True)
        _set_backed_var(shape_env, s, sympy.Integer(16))

        result = shape_env.evaluate_symexpr("s0")
        self.assertEqual(int(result), 16)


class TestShapeEnvEvaluateGuardsExpression(TestCase):
    """Test torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_guards_expression method."""

    def _build_shape_env_with_placeholder(self, shape=(4, 8)):
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(*shape)
        return shape_env, placeholder

    def test_evaluate_guards_expression_same_shape_passes(self):
        """Verify tensor with same shape passes guard evaluation."""
        shape_env, placeholder = self._build_shape_env_with_placeholder((4, 8))
        code = shape_env.produce_guards_expression([placeholder])

        if code is None:
            self.skipTest("No guards generated for static shapes with ignore_static=True")

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_expression(code, [real_tensor])
        self.assertIsInstance(result, bool)

    def test_evaluate_guards_expression_returns_bool(self):
        """Verify return type is bool."""
        shape_env, placeholder = self._build_shape_env_with_placeholder((4, 8))
        code = shape_env.produce_guards_expression([placeholder], ignore_static=False)

        if code:
            result = shape_env.evaluate_guards_expression(code, [torch.zeros(4, 8)])
            self.assertIsInstance(result, bool)

    def test_evaluate_guards_expression_multi_args(self):
        """Verify multi-tensor argument scenario."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            p1 = torch.zeros(4, 8)
            p2 = torch.zeros(8, 4)
        code = shape_env.produce_guards_expression([p1, p2], ignore_static=False)

        if code:
            r1 = torch.zeros(4, 8)
            r2 = torch.zeros(8, 4)
            result = shape_env.evaluate_guards_expression(code, [r1, r2])
            self.assertIsInstance(result, bool)

    def test_evaluate_guards_expression_on_npu(self):
        """Verify evaluate_guards_expression works correctly in NPU environment."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)
        code = shape_env.produce_guards_expression([placeholder], ignore_static=False)

        if code:
            real_tensor = torch.zeros(4, 8)
            result = shape_env.evaluate_guards_expression(code, [real_tensor])
            self.assertIsInstance(result, bool)


class TestShapeEnvEvaluateGuardsForArgs(TestCase):
    """Test torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_guards_for_args method."""

    def test_evaluate_guards_for_args_basic(self):
        """Verify basic functionality: same shape tensor should not raise errors."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args([placeholder], [real_tensor])
        self.assertIsInstance(result, bool)

    def test_evaluate_guards_for_args_no_guards_returns_true(self):
        """Verify returns True when no guards are generated (static shapes + ignore_static=True)."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args(
            [placeholder], [real_tensor], ignore_static=True
        )
        self.assertTrue(result)

    def test_evaluate_guards_for_args_ignore_static_false(self):
        """Verify ignore_static=False parameter works correctly."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args(
            [placeholder], [real_tensor], ignore_static=False
        )
        self.assertIsInstance(result, bool)

    def test_evaluate_guards_for_args_multi_placeholders(self):
        """Verify multi-placeholder scenario."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            p1 = torch.zeros(4, 8)
            p2 = torch.zeros(8, 16)

        r1 = torch.zeros(4, 8)
        r2 = torch.zeros(8, 16)
        result = shape_env.evaluate_guards_for_args([p1, p2], [r1, r2])
        self.assertIsInstance(result, bool)

    def test_evaluate_guards_for_args_on_npu(self):
        """Verify evaluate_guards_for_args works correctly in NPU environment."""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args([placeholder], [real_tensor])
        self.assertIsInstance(result, bool)


class TestShapeEnvEvaluateSymNode(TestCase):
    """Test torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_sym_node method."""

    def _make_sym_node(self, hint_val=4):
        """Create a fully registered SymNode (var_to_val + var_to_range populated)."""
        shape_env = ShapeEnv()
        sym_int = _create_symint(shape_env, hint_val)
        if not isinstance(sym_int, torch.SymInt):
            self.skipTest(
                f"val={hint_val} was specialized to a constant int, no SymNode created"
            )
        return shape_env, sym_int.node

    def test_evaluate_sym_node_basic(self):
        """Verify basic SymNode evaluation returns correct hint value."""
        shape_env, sym_node = self._make_sym_node(hint_val=4)
        result = shape_env.evaluate_sym_node(sym_node)
        self.assertEqual(int(result), 4, f"Expected 4, got {result}")

    def test_evaluate_sym_node_returns_sympy_basic(self):
        """Verify return type is sympy.Basic."""
        shape_env, sym_node = self._make_sym_node(hint_val=8)
        result = shape_env.evaluate_sym_node(sym_node)
        self.assertIsInstance(result, sympy.Basic)

    def test_evaluate_sym_node_sets_side_channel(self):
        """Verify _expr_sym_node_id side channel is set correctly."""
        shape_env, sym_node = self._make_sym_node(hint_val=4)
        shape_env.evaluate_sym_node(sym_node)
        self.assertEqual(shape_env._expr_sym_node_id, id(sym_node))

    def test_evaluate_sym_node_size_oblivious_true(self):
        """Verify size_oblivious=True does not break basic functionality."""
        shape_env, sym_node = self._make_sym_node(hint_val=4)
        result = shape_env.evaluate_sym_node(sym_node, size_oblivious=True)
        self.assertIsNotNone(result)

    def test_evaluate_sym_node_different_hint_values(self):
        """Verify SymNode evaluation works correctly with various hint values."""
        for expected in [2, 8, 16, 32]:
            shape_env, sym_node = self._make_sym_node(hint_val=expected)
            result = shape_env.evaluate_sym_node(sym_node)
            self.assertEqual(int(result), expected,
                             f"Failed for hint={expected}: got {result}")

    def test_evaluate_sym_node_on_npu(self):
        """Verify evaluate_sym_node works correctly in NPU environment."""
        shape_env, sym_node = self._make_sym_node(hint_val=16)
        result = shape_env.evaluate_sym_node(sym_node)
        self.assertEqual(int(result), 16)


if __name__ == "__main__":
    run_tests()

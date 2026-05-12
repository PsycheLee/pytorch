"""
Add validation cases for torch.fx.experimental.symbolic_shapes APIs on NPU:
1. PyTorch community lacks test cases for has_free_unbacked_symbols,
   hint_int, InnerTensorKey and InnerTensorKey.get, so this file is extended.
2. This file validates the above APIs (extendable).
"""
import unittest

import torch
import torch_npu
from torch.fx import Graph
from torch.fx.experimental.symbolic_shapes import (
    ShapeEnv,
    has_free_unbacked_symbols,
    hint_int,
    InnerTensorKey,
    is_accessor_node,
    is_concrete_bool,
    is_concrete_float,
    is_concrete_int,
    is_symbolic,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class TestSymbolicShapes(TestCase):
    @unittest.skipUnless(torch.npu.is_available(), "requires npu")
    def test_is_accessor_node_with_call_method(self):
        graph = Graph()
        x = graph.placeholder("x")
        x.meta["example_value"] = torch.randn(2, 3).npu()

        size_node = graph.call_method("size", args=(x, 0))
        self.assertTrue(is_accessor_node(size_node))

    def test_is_accessor_node_with_call_function(self):
        graph = Graph()
        x = graph.placeholder("x")

        size_node = graph.call_function(torch.ops.aten.sym_size.int, args=(x, 0))
        add_node = graph.call_function(torch.ops.aten.add.Tensor, args=(x, x))

        self.assertTrue(is_accessor_node(size_node))
        self.assertFalse(is_accessor_node(add_node))

    @unittest.skipUnless(torch.npu.is_available(), "requires npu")
    def test_is_concrete_int_with_literal_and_npu_shape(self):
        x = torch.randn(2, 3).npu()
        sym_int = ShapeEnv().create_unbacked_symint()

        self.assertTrue(is_concrete_int(3))
        self.assertTrue(is_concrete_int(x.size(0)))
        self.assertFalse(is_concrete_int(sym_int))
        self.assertFalse(is_symbolic(x.size(0)))
        self.assertTrue(is_symbolic(sym_int))

    def test_is_concrete_float_with_literal_and_symbolic_value(self):
        sym_float = ShapeEnv().create_unbacked_symfloat()

        self.assertTrue(is_concrete_float(1.5))
        self.assertFalse(is_concrete_float(sym_float))
        self.assertFalse(is_symbolic(1.5))
        self.assertTrue(is_symbolic(sym_float))

    def test_is_concrete_bool_with_literal_and_symbolic_value(self):
        sym_bool = ShapeEnv().create_unbacked_symbool()

        self.assertTrue(is_concrete_bool(True))
        self.assertFalse(is_concrete_bool(sym_bool))
        self.assertFalse(is_symbolic(True))
        self.assertTrue(is_symbolic(sym_bool))

    # hint_int tests
    def test_hint_int_with_int(self):
        self.assertEqual(hint_int(5), 5)
        self.assertEqual(hint_int(0), 0)
        self.assertEqual(hint_int(-3), -3)

    def test_hint_int_with_backed_symint(self):
        import sympy

        shape_env = ShapeEnv()
        sym_int = shape_env.create_symintnode(sympy.Symbol("s0"), hint=8)
        self.assertEqual(hint_int(sym_int), 8)

    def test_hint_int_with_unbacked_symint_fallback(self):
        shape_env = ShapeEnv()
        sym_int = shape_env.create_unbacked_symint()
        result = hint_int(sym_int, fallback=10)
        self.assertIsInstance(result, int)

    def test_hint_int_with_unbacked_symint_no_fallback_raises(self):
        from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

        shape_env = ShapeEnv()
        sym_int = shape_env.create_unbacked_symint()
        with self.assertRaises(GuardOnDataDependentSymNode):
            hint_int(sym_int)

    @unittest.skipUnless(torch.npu.is_available(), "requires npu")
    def test_hint_int_with_npu_tensor_size(self):
        x = torch.randn(3, 4).npu()
        self.assertEqual(hint_int(x.size(0)), 3)
        self.assertEqual(hint_int(x.size(1)), 4)

    @unittest.skipUnless(torch.npu.is_available(), "requires npu")
    def test_hint_int_with_npu_tensor_stride_and_offset(self):
        x = torch.randn(3, 5).npu()
        self.assertEqual(hint_int(x.stride(0)), 5)
        self.assertEqual(hint_int(x.storage_offset()), 0)

    # has_free_unbacked_symbols tests
    def test_has_free_unbacked_symbols_with_int(self):
        self.assertFalse(has_free_unbacked_symbols(3))
        self.assertFalse(has_free_unbacked_symbols(0))

    def test_has_free_unbacked_symbols_with_unbacked_symint(self):
        shape_env = ShapeEnv()
        sym_int = shape_env.create_unbacked_symint()
        self.assertTrue(has_free_unbacked_symbols(sym_int))

    def test_has_free_unbacked_symbols_with_unbacked_symfloat(self):
        shape_env = ShapeEnv()
        sym_float = shape_env.create_unbacked_symfloat()
        self.assertTrue(has_free_unbacked_symbols(sym_float))

    def test_has_free_unbacked_symbols_with_backed_symint(self):
        import sympy

        shape_env = ShapeEnv()
        sym_int = shape_env.create_symintnode(sympy.Symbol("s0"), hint=5)
        self.assertFalse(has_free_unbacked_symbols(sym_int))

    def test_has_free_unbacked_symbols_with_list(self):
        shape_env = ShapeEnv()
        sym_int = shape_env.create_unbacked_symint()
        self.assertFalse(has_free_unbacked_symbols([3, 5]))
        self.assertTrue(has_free_unbacked_symbols([3, sym_int]))

    @unittest.skipUnless(torch.npu.is_available(), "requires npu")
    def test_has_free_unbacked_symbols_with_npu_tensor(self):
        x = torch.randn(2, 3).npu()
        self.assertFalse(has_free_unbacked_symbols(x))

    # InnerTensorKey tests
    def test_inner_tensor_key_str(self):
        self.assertEqual(str(InnerTensorKey("data")), ".data")
        self.assertEqual(str(InnerTensorKey("weight")), ".weight")
        self.assertEqual(str(InnerTensorKey("bias")), ".bias")

    def test_inner_tensor_key_get(self):
        class DummyObj:
            inner = 42
            name = "test"

        obj = DummyObj()
        self.assertEqual(InnerTensorKey("inner").get(obj), 42)
        self.assertEqual(InnerTensorKey("name").get(obj), "test")

    def test_inner_tensor_key_get_missing_attr_raises(self):
        class EmptyObj:
            pass

        with self.assertRaises(AttributeError):
            InnerTensorKey("nonexistent").get(EmptyObj())

    def test_inner_tensor_key_equality(self):
        k1 = InnerTensorKey("data")
        k2 = InnerTensorKey("data")
        k3 = InnerTensorKey("weight")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

    def test_inner_tensor_key_hashable(self):
        k1 = InnerTensorKey("data")
        k2 = InnerTensorKey("weight")
        d = {k1: 1, k2: 2}
        self.assertEqual(d[k1], 1)
        self.assertEqual(d[k2], 2)

    def test_inner_tensor_key_frozen(self):
        key = InnerTensorKey("data")
        with self.assertRaises(Exception):
            key.inner_name = "other"

    @unittest.skipUnless(torch.npu.is_available(), "requires npu")
    def test_inner_tensor_key_get_with_npu_tensor(self):
        class TensorWrapper:
            def __init__(self, t):
                self.data = t

        t = torch.randn(2, 3).npu()
        wrapper = TensorWrapper(t)
        result = InnerTensorKey("data").get(wrapper)
        self.assertTrue(result.is_npu)
        self.assertEqual(result.shape, t.shape)


if __name__ == "__main__":
    run_tests()

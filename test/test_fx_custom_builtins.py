# Owner(s): ["module: test"]

import torch
from torch.fx.experimental.symbolic_shapes import SymbolicContext
from torch.fx.graph import _CustomBuiltin, _custom_builtins
from torch.testing._internal.common_utils import TestCase, run_tests


class TestFxCustomBuiltins(TestCase):

    def test_custom_builtins_items(self):
        items = _custom_builtins.items()
        self.assertIsNotNone(items)
        items_list = list(items)
        self.assertGreater(len(items_list), 0)
        for key, value in items_list:
            self.assertIsInstance(key, str)
            self.assertIsInstance(value, _CustomBuiltin)

    def test_CustomBuiltin_type(self):
        self.assertIsNotNone(_CustomBuiltin)
        self.assertEqual(_CustomBuiltin.__module__, "torch.fx.graph")

    def test_CustomBuiltin_instance(self):
        builtin = _custom_builtins["inf"]
        self.assertIsNotNone(builtin)
        self.assertIsInstance(builtin, _CustomBuiltin)

    def test_SymbolicContext_import(self):
        self.assertIsNotNone(SymbolicContext)
        self.assertEqual(
            SymbolicContext.__module__,
            "torch.fx.experimental.symbolic_shapes"
        )

    def test_SymbolicContext_instance(self):
        ctx = SymbolicContext()
        self.assertIsNotNone(ctx)
        self.assertIsInstance(ctx, SymbolicContext)


if __name__ == "__main__":
    run_tests()
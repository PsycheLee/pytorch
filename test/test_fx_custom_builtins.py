import torch
import torch.fx


class TestFxCustomBuiltins:

    def test_custom_builtins_items(self):
        from torch.fx.graph import _custom_builtins
        items = _custom_builtins.items()
        assert items is not None

    def test_CustomBuiltin(self):
        from torch.fx.graph import _CustomBuiltin
        assert _CustomBuiltin is not None

    def test_SymbolicContext(self):
        from torch.fx.experimental.symbolic_shapes import SymbolicContext
        assert SymbolicContext is not None


if __name__ == "__main__":
    t = TestFxCustomBuiltins()
    t.test_custom_builtins_items()
    print("[PASS] _custom_builtins.items")
    t.test_CustomBuiltin()
    print("[PASS] _CustomBuiltin")
    t.test_SymbolicContext()
    print("[PASS] SymbolicContext")
    print("全部通过")

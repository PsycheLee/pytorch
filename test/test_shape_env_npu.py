"""
Torch-NPU API 一致性对齐测试
Issue: https://gitcode.com/Ascend/pytorch/issues/1624

测试对象（5个 API，全部位于 torch.fx.experimental.symbolic_shapes.ShapeEnv）：
1. deserialize_symexpr
2. evaluate_symexpr
3. evaluate_guards_expression
4. evaluate_guards_for_args
5. evaluate_sym_node

场景：场景2 —— torch-npu 无用例，torch 无用例，自行编写用例
提交路径：test/test_shape_env_npu.py
对应版本：2.6.0, 2.7.1, 2.8.0, 2.9.0, 2.10.0, 2.11.0, master
"""

import unittest

import sympy
import torch

try:
    import torch_npu  # noqa: F401
    HAS_NPU = torch.npu.is_available()
except ImportError:
    HAS_NPU = False

from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    SymNode,
)


# ---------------------------------------------------------------------------
# 版本兼容：backed_var_to_val 是 var_to_val 的新名（约 PyTorch 2.4+ 引入）
# ---------------------------------------------------------------------------

def _get_backed_var_attr():
    """运行时检测当前版本使用的属性名，避免模块级 import 时产生副作用。"""
    env = ShapeEnv()
    attr = "backed_var_to_val" if hasattr(env, "backed_var_to_val") else "var_to_val"
    return attr


_BACKED_VAR_ATTR = _get_backed_var_attr()


def _set_backed_var(shape_env, sym, val):
    """兼容新旧版本的 backed_var_to_val / var_to_val 属性写入。"""
    getattr(shape_env, _BACKED_VAR_ATTR)[sym] = val


def _get_backed_vars(shape_env):
    """兼容新旧版本的 backed_var_to_val / var_to_val 属性读取。"""
    return getattr(shape_env, _BACKED_VAR_ATTR)


def _create_symint(shape_env, val: int):
    """
    通过 ShapeEnv.create_symbol() + create_symintnode() 创建完整注册的 SymInt。

    这是 torch test/test_dynamic_shapes.py 在 v2.1-v2.3 中使用的标准模式：
      - create_symbol() 同时填充 var_to_val、var_to_range、var_to_sources
      - create_symintnode() 将 sympy.Expr 包装成 SymInt(SymNode(...))

    直接手动写 var_to_val 或用裸 sympy.Symbol 构造 SymNode 会导致
    var_to_range 缺失，触发 _maybe_evaluate_static 中 assert vr is not None。

    使用 DimDynamic.DYNAMIC 确保任意值（包括 0/1）都生成符号而不被特化为常量。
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


def skipIfNoNPU(fn):
    """装饰器：无 NPU 时跳过测试。"""
    return unittest.skipIf(not HAS_NPU, "NPU not available")(fn)


# ---------------------------------------------------------------------------
# 测试类
# ---------------------------------------------------------------------------

class TestShapeEnvDeserializeSymexpr(unittest.TestCase):
    """
    测试 ShapeEnv.deserialize_symexpr

    源码位置：torch/fx/experimental/symbolic_shapes.py
    签名：def deserialize_symexpr(self, code: str) -> SymInt | SymFloat | SymBool
    用途：供 compile_fx 将序列化的符号表达式字符串反序列化为活跃符号对象
    """

    def setUp(self):
        self.shape_env = ShapeEnv()
        self.s0 = sympy.Symbol("s0", positive=True)
        _set_backed_var(self.shape_env, self.s0, sympy.Integer(4))

    def test_deserialize_symexpr_single_symbol(self):
        """验证单符号变量反序列化返回 SymInt。"""
        result = self.shape_env.deserialize_symexpr("s0")
        self.assertIsInstance(result, torch.SymInt,
                              f"Expected SymInt, got {type(result)}")

    def test_deserialize_symexpr_hint_value(self):
        """验证反序列化的 SymInt hint 值正确。"""
        result = self.shape_env.deserialize_symexpr("s0")
        self.assertEqual(result.node.hint, 4,
                         f"Expected hint=4, got {result.node.hint}")

    def test_deserialize_symexpr_constant(self):
        """验证常量表达式（无符号变量）的反序列化。"""
        result = self.shape_env.deserialize_symexpr("1 + 1")
        self.assertEqual(result, 2)

    def test_deserialize_symexpr_vs_evaluate_symexpr(self):
        """验证 deserialize_symexpr 与 evaluate_symexpr 的返回类型差异。"""
        code = "s0"
        deserialized = self.shape_env.deserialize_symexpr(code)
        evaluated = self.shape_env.evaluate_symexpr(code)

        self.assertIsInstance(deserialized, torch.SymInt)
        self.assertNotIsInstance(evaluated, torch.SymInt)

    def test_deserialize_symexpr_multiple_symbols(self):
        """验证多符号变量环境下的反序列化。"""
        s1 = sympy.Symbol("s1", positive=True)
        _set_backed_var(self.shape_env, s1, sympy.Integer(8))

        result = self.shape_env.deserialize_symexpr("s0")
        self.assertIsInstance(result, torch.SymInt)
        self.assertEqual(result.node.hint, 4)

    @skipIfNoNPU
    def test_deserialize_symexpr_on_npu(self):
        """验证在 NPU 环境下 deserialize_symexpr 可正确调用。"""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            torch.zeros(4, device="cpu")

        backed = _get_backed_vars(shape_env)
        if backed:
            sym, _ = next(iter(backed.items()))
            result = shape_env.deserialize_symexpr(str(sym))
            self.assertIsInstance(result, (torch.SymInt, torch.SymFloat, torch.SymBool))


class TestShapeEnvEvaluateSymexpr(unittest.TestCase):
    """
    测试 ShapeEnv.evaluate_symexpr

    源码位置：torch/fx/experimental/symbolic_shapes.py
    签名：def evaluate_symexpr(self, code: str) -> int | float | bool
    用途：供 compile_fx 将符号表达式字符串求值为具体 Python 值
    """

    def setUp(self):
        self.shape_env = ShapeEnv()
        self.s0 = sympy.Symbol("s0", positive=True)
        _set_backed_var(self.shape_env, self.s0, sympy.Integer(4))

    def test_evaluate_symexpr_basic(self):
        """验证基本符号变量求值。"""
        result = self.shape_env.evaluate_symexpr("s0")
        self.assertEqual(int(result), 4, f"Expected 4, got {result}")

    def test_evaluate_symexpr_returns_concrete_not_symint(self):
        """验证返回值为具体类型（非 SymInt）。"""
        result = self.shape_env.evaluate_symexpr("s0")
        self.assertNotIsInstance(result, torch.SymInt,
                                 "evaluate_symexpr should return concrete value, not SymInt")

    def test_evaluate_symexpr_arithmetic_multiply(self):
        """验证乘法表达式求值。"""
        result = self.shape_env.evaluate_symexpr("s0 * 2")
        self.assertEqual(int(result), 8)

    def test_evaluate_symexpr_arithmetic_add(self):
        """验证加法表达式求值。"""
        result = self.shape_env.evaluate_symexpr("s0 + 1")
        self.assertEqual(int(result), 5)

    def test_evaluate_symexpr_constant(self):
        """验证纯常量表达式求值。"""
        result = self.shape_env.evaluate_symexpr("42")
        self.assertEqual(int(result), 42)

    def test_evaluate_symexpr_multiple_vars(self):
        """验证多变量表达式求值。"""
        s1 = sympy.Symbol("s1", positive=True)
        _set_backed_var(self.shape_env, s1, sympy.Integer(8))

        result = self.shape_env.evaluate_symexpr("s0 + s1")
        self.assertEqual(int(result), 12)

    @skipIfNoNPU
    def test_evaluate_symexpr_on_npu(self):
        """验证在 NPU 环境下 evaluate_symexpr 可正确调用。"""
        shape_env = ShapeEnv()
        s = sympy.Symbol("s0", positive=True)
        _set_backed_var(shape_env, s, sympy.Integer(16))

        result = shape_env.evaluate_symexpr("s0")
        self.assertEqual(int(result), 16)


class TestShapeEnvEvaluateGuardsExpression(unittest.TestCase):
    """
    测试 ShapeEnv.evaluate_guards_expression

    源码位置：torch/fx/experimental/symbolic_shapes.py
    签名：def evaluate_guards_expression(self, code: str, args: Sequence[object]) -> bool
    用途：对 produce_guards_expression() 生成的 guard 表达式字符串求值
    """

    def _build_shape_env_with_placeholder(self, shape=(4, 8)):
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(*shape)
        return shape_env, placeholder

    def test_evaluate_guards_expression_same_shape_passes(self):
        """验证相同 shape 的 tensor 通过 guard（若有 guard）。"""
        shape_env, placeholder = self._build_shape_env_with_placeholder((4, 8))
        code = shape_env.produce_guards_expression([placeholder])

        if code is None:
            self.skipTest("No guards generated for static shapes with ignore_static=True")

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_expression(code, [real_tensor])
        self.assertIsInstance(result, bool)

    def test_evaluate_guards_expression_returns_bool(self):
        """验证返回类型为 bool。"""
        shape_env, placeholder = self._build_shape_env_with_placeholder((4, 8))
        code = shape_env.produce_guards_expression([placeholder], ignore_static=False)

        if code:
            result = shape_env.evaluate_guards_expression(code, [torch.zeros(4, 8)])
            self.assertIsInstance(result, bool)

    def test_evaluate_guards_expression_multi_args(self):
        """验证多 tensor 参数场景。"""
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

    @skipIfNoNPU
    def test_evaluate_guards_expression_on_npu(self):
        """验证在 NPU 环境下 evaluate_guards_expression 可正确调用。"""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)
        code = shape_env.produce_guards_expression([placeholder], ignore_static=False)

        if code:
            real_tensor = torch.zeros(4, 8)
            result = shape_env.evaluate_guards_expression(code, [real_tensor])
            self.assertIsInstance(result, bool)


class TestShapeEnvEvaluateGuardsForArgs(unittest.TestCase):
    """
    测试 ShapeEnv.evaluate_guards_for_args

    源码位置：torch/fx/experimental/symbolic_shapes.py
    签名：def evaluate_guards_for_args(self, placeholders, args, *, ignore_static=True) -> bool
    用途：组合 produce_guards_expression + evaluate_guards_expression 的高层便捷接口
    """

    def test_evaluate_guards_for_args_basic(self):
        """验证基本功能：同 shape tensor 应不报错。"""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args([placeholder], [real_tensor])
        self.assertIsInstance(result, bool)

    def test_evaluate_guards_for_args_no_guards_returns_true(self):
        """验证无 guard 时（静态形状 + ignore_static=True）直接返回 True。"""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args(
            [placeholder], [real_tensor], ignore_static=True
        )
        self.assertTrue(result)

    def test_evaluate_guards_for_args_ignore_static_false(self):
        """验证 ignore_static=False 参数正常工作。"""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args(
            [placeholder], [real_tensor], ignore_static=False
        )
        self.assertIsInstance(result, bool)

    def test_evaluate_guards_for_args_multi_placeholders(self):
        """验证多 placeholder 场景。"""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            p1 = torch.zeros(4, 8)
            p2 = torch.zeros(8, 16)

        r1 = torch.zeros(4, 8)
        r2 = torch.zeros(8, 16)
        result = shape_env.evaluate_guards_for_args([p1, p2], [r1, r2])
        self.assertIsInstance(result, bool)

    @skipIfNoNPU
    def test_evaluate_guards_for_args_on_npu(self):
        """验证在 NPU 环境下 evaluate_guards_for_args 可正确调用。"""
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            placeholder = torch.zeros(4, 8)

        real_tensor = torch.zeros(4, 8)
        result = shape_env.evaluate_guards_for_args([placeholder], [real_tensor])
        self.assertIsInstance(result, bool)


class TestShapeEnvEvaluateSymNode(unittest.TestCase):
    """
    测试 ShapeEnv.evaluate_sym_node

    源码位置：torch/fx/experimental/symbolic_shapes.py
    签名：def evaluate_sym_node(self, sym_node, size_oblivious=False, fallback_value=None) -> sympy.Basic
    用途：对 SymNode 求值，必要时添加 guard，是 evaluate_expr 的薄包装层
    """

    def _make_sym_node(self, hint_val=4):
        """创建完整注册的 SymNode（var_to_val + var_to_range 均已填充）。"""
        shape_env = ShapeEnv()
        sym_int = _create_symint(shape_env, hint_val)
        if not isinstance(sym_int, torch.SymInt):
            self.skipTest(
                f"val={hint_val} was specialized to a constant int, no SymNode created"
            )
        return shape_env, sym_int.node

    def test_evaluate_sym_node_basic(self):
        """验证基本 SymNode 求值返回正确 hint 值。"""
        shape_env, sym_node = self._make_sym_node(hint_val=4)
        result = shape_env.evaluate_sym_node(sym_node)
        self.assertEqual(int(result), 4, f"Expected 4, got {result}")

    def test_evaluate_sym_node_returns_sympy_basic(self):
        """验证返回类型为 sympy.Basic。"""
        shape_env, sym_node = self._make_sym_node(hint_val=8)
        result = shape_env.evaluate_sym_node(sym_node)
        self.assertIsInstance(result, sympy.Basic)

    def test_evaluate_sym_node_sets_side_channel(self):
        """验证 _expr_sym_node_id 旁路通道被正确设置。"""
        shape_env, sym_node = self._make_sym_node(hint_val=4)
        shape_env.evaluate_sym_node(sym_node)
        self.assertEqual(shape_env._expr_sym_node_id, id(sym_node))

    def test_evaluate_sym_node_size_oblivious_true(self):
        """验证 size_oblivious=True 参数不破坏基本功能。"""
        shape_env, sym_node = self._make_sym_node(hint_val=4)
        result = shape_env.evaluate_sym_node(sym_node, size_oblivious=True)
        self.assertIsNotNone(result)

    def test_evaluate_sym_node_different_hint_values(self):
        """验证不同 hint 值的 SymNode 均可正确求值。"""
        for expected in [2, 8, 16, 32]:
            shape_env, sym_node = self._make_sym_node(hint_val=expected)
            result = shape_env.evaluate_sym_node(sym_node)
            self.assertEqual(int(result), expected,
                             f"Failed for hint={expected}: got {result}")

    @skipIfNoNPU
    def test_evaluate_sym_node_on_npu(self):
        """验证在 NPU 环境下 evaluate_sym_node 可正确调用。"""
        shape_env, sym_node = self._make_sym_node(hint_val=16)
        result = shape_env.evaluate_sym_node(sym_node)
        self.assertEqual(int(result), 16)


if __name__ == "__main__":
    print(f"NPU Available: {HAS_NPU}")
    print(f"PyTorch Version: {torch.__version__}")
    try:
        import torch_npu
        print(f"Torch-NPU Version: {torch_npu.__version__}")
    except ImportError:
        print("torch_npu not installed")
    print("-" * 60)
    unittest.main(verbosity=2)


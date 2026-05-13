"""DVM (Device Virtual Machine) eager fusion tests.

All tests compare DVM enabled (set env TORCH_NPU_LAZY_FUSION)
vs DVM disabled (no env var set at all) by running the same computation
in two separate subprocesses.

Includes:
  - Individual op correctness (unary, binary, comparison, activation, reduce, matmul, foreach)
  - Edge cases (empty, scalar, non-contiguous, int, large, inplace)
  - Heterogeneous execution (Ascend -> CPU -> Ascend round-trips, CPU reductions, backward)
  - Guarded fallbacks (CPU out tensors, unsupported optional inputs)
  - Fusion patterns (chains, RMSNorm, SwiGLU, attention, LayerNorm, Adam)
  - Small network forward+backward (MLP, Transformer FFN, training loop, attention)
  - Op-level flags (disable_ops, enable_ops_only)
  - BatchNorm ops

Usage:
    python test_dvm.py -v
"""

import os
import sys
import unittest
import subprocess
import tempfile


def _run_in_subprocess_raw(code, dvm_enabled, save_path=None):
    """Run code in a subprocess, optionally with DVM enabled."""
    env = os.environ.copy()
    # Remove any existing DVM flags to ensure clean state
    env.pop("TORCH_NPU_LAZY_FUSION", None)
    if dvm_enabled:
        env["TORCH_NPU_LAZY_FUSION"] = "True"
    full_code = f"""
import numpy as np
import torch, torch_npu
torch.manual_seed(42)
np.random.seed(1)
{code}
{"torch.save(result, " + repr(save_path) + ")" if save_path is not None else ""}
"""
    return subprocess.run(
        [sys.executable, "-c", full_code],
        env=env, capture_output=True, text=True, timeout=120
    )


def _run_in_subprocess(code, dvm_enabled, save_path):
    """Run code in a subprocess, optionally with DVM enabled, and persist result."""
    r = _run_in_subprocess_raw(code, dvm_enabled, save_path)
    if r.returncode != 0:
        raise RuntimeError(
            f"Subprocess (dvm={'on' if dvm_enabled else 'off'}) failed:\n{r.stderr[-500:]}"
        )


def compare_dvm_on_off(code):
    """Run code with DVM on and off, return (result_off, result_on)."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        path_off = os.path.join(tmpdir, "off.pt")
        path_on = os.path.join(tmpdir, "on.pt")
        _run_in_subprocess(code, dvm_enabled=False, save_path=path_off)
        _run_in_subprocess(code, dvm_enabled=True, save_path=path_on)
        r_off = torch.load(path_off, weights_only=False)
        r_on = torch.load(path_on, weights_only=False)
        return r_off, r_on


def compare_dvm_on_off_error(code):
    """Run code with DVM on and off, return subprocess results for error-path checks."""
    r_off = _run_in_subprocess_raw(code, dvm_enabled=False)
    r_on = _run_in_subprocess_raw(code, dvm_enabled=True)
    return r_off, r_on


class _DvmTestBase(unittest.TestCase):
    """Base class with assertion helpers."""

    def _assert_match(self, r_off, r_on, atol=0, msg=""):
        import torch
        if isinstance(r_off, dict):
            for key in r_off:
                self._assert_match(r_off[key], r_on[key], atol, msg=f" key={key}")
        elif isinstance(r_off, (list, tuple)):
            for i, (a, b) in enumerate(zip(r_off, r_on)):
                self._assert_match(a, b, atol, msg=f" idx={i}")
        elif isinstance(r_off, torch.Tensor):
            if r_off.is_floating_point():
                try:
                    torch.testing.assert_close(
                        r_off,
                        r_on,
                        rtol=atol,
                        atol=atol,
                        equal_nan=True,
                    )
                except Exception as err:
                    if not msg:
                        raise
                    raise type(err)(f"{msg}\n{err}") from err
            else:
                self.assertTrue(torch.equal(r_off, r_on), f"Mismatch{msg}")
        else:
            self.assertEqual(r_off, r_on, msg)


# =============================================================================
# Individual op tests (batched by category to reduce subprocess launches)
# =============================================================================

class TestDvmUnaryOps(_DvmTestBase):
    """Unary ops: abs, neg, sqrt, exp, exp_, reciprocal."""

    def test_unary_ops(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
x_pos = torch.rand(4, 128) + 0.1
x_exp = torch.randn(4, 128) * 0.5  # avoid overflow

result = {
    "abs": torch.abs(x.npu()).cpu(),
    "neg": torch.neg(x.npu()).cpu(),
    "sqrt": torch.sqrt(x_pos.npu()).cpu(),
    "exp": torch.exp(x_exp.npu()).cpu(),
    "reciprocal": torch.reciprocal(x_pos.npu()).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_exp_inplace(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128) * 0.5
x_npu = x.clone().npu()
x_npu.exp_()
result = x_npu.cpu()
""")
        self._assert_match(r_off, r_on)

class TestDvmBinaryOps(_DvmTestBase):
    """Binary ops: add, sub, mul, div (tensor and scalar, normal and inplace)."""

    def test_binary_ops(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
y = torch.randn(4, 128)
y_pos = torch.rand(4, 128) + 0.1

result = {
    "add_scalar": torch.add(x.npu(), 1.5).cpu(),
    "add_scalar_alpha": torch.add(x.npu(), 1.5, alpha=2.0).cpu(),
    "add": (x.npu() + y.npu()).cpu(),
    "add_alpha": torch.add(x.npu(), y.npu(), alpha=2.5).cpu(),
    "sub": (x.npu() - y.npu()).cpu(),
    "mul_scalar": (x.npu() * 3.14).cpu(),
    "mul_tensor": (x.npu() * y.npu()).cpu(),
    "div_scalar": (x.npu() / 2.0).cpu(),
    "div_tensor": (x.npu() / y_pos.npu()).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_add_scalar_types(self):
        r_off, r_on = compare_dvm_on_off("""
x_fp32 = torch.randn(4, 128, dtype=torch.float32).npu()
x_fp16 = torch.randn(4, 128, dtype=torch.float16).npu()
x_bf16 = torch.randn(4, 128, dtype=torch.float32).bfloat16().npu()
x_int = torch.randint(-32, 32, (4, 128), dtype=torch.int32).npu()

result = {
    "fp32": {
        "long_long": torch.ops.aten.add.Scalar(x_fp32, 2, 3).cpu(),
        "double_double": torch.ops.aten.add.Scalar(x_fp32, 1.5, 2.0).cpu(),
        "long_double": torch.ops.aten.add.Scalar(x_fp32, 2, 2.5).cpu(),
        "double_long": torch.ops.aten.add.Scalar(x_fp32, 1.5, 2).cpu(),
    },
    "fp16": {
        "long_long": torch.ops.aten.add.Scalar(x_fp16, 2, 3).cpu(),
        "double_double": torch.ops.aten.add.Scalar(x_fp16, 1.5, 2.0).cpu(),
        "long_double": torch.ops.aten.add.Scalar(x_fp16, 2, 2.5).cpu(),
        "double_long": torch.ops.aten.add.Scalar(x_fp16, 1.5, 2).cpu(),
    },
    "bf16": {
        "long_long": torch.ops.aten.add.Scalar(x_bf16, 2, 3).cpu(),
        "double_double": torch.ops.aten.add.Scalar(x_bf16, 1.5, 2.0).cpu(),
        "long_double": torch.ops.aten.add.Scalar(x_bf16, 2, 2.5).cpu(),
        "double_long": torch.ops.aten.add.Scalar(x_bf16, 1.5, 2).cpu(),
    },
    "int32": {
        "long_long": torch.ops.aten.add.Scalar(x_int, 2, 3).cpu(),
    },
}
""")
        self._assert_match(r_off["fp32"], r_on["fp32"])
        self._assert_match(r_off["fp16"], r_on["fp16"])
        self._assert_match(r_off["bf16"], r_on["bf16"])
        self._assert_match(r_off["int32"], r_on["int32"])

    def test_add_tensor_with_cpu_zero_dim_tensor(self):
        r_off, r_on = compare_dvm_on_off("""
x_fp32 = torch.randn(4, 128, dtype=torch.float32).npu()
x_fp16 = torch.randn(4, 128, dtype=torch.float16).npu()
x_bf16 = torch.randn(4, 128, dtype=torch.float32).bfloat16().npu()
x_int = torch.randint(-32, 32, (4, 128), dtype=torch.int32).npu()

cpu_scalar_literal = torch.tensor(0.25, dtype=torch.float32)
cpu_scalar_from_cpu_op = torch.sigmoid(torch.tensor(-0.7, dtype=torch.float32))
cpu_int_scalar = torch.tensor(2, dtype=torch.int64)

result = {
    "fp32": {
        "literal": torch.ops.aten.add.Tensor(x_fp32, cpu_scalar_literal, alpha=2.0).cpu(),
        "cpu_op": torch.ops.aten.add.Tensor(x_fp32, cpu_scalar_from_cpu_op, alpha=2.0).cpu(),
    },
    "fp16": {
        "literal": torch.ops.aten.add.Tensor(x_fp16, cpu_scalar_literal, alpha=2.0).cpu(),
        "cpu_op": torch.ops.aten.add.Tensor(x_fp16, cpu_scalar_from_cpu_op, alpha=2.0).cpu(),
    },
    "bf16": {
        "literal": torch.ops.aten.add.Tensor(x_bf16, cpu_scalar_literal, alpha=2.0).cpu(),
        "cpu_op": torch.ops.aten.add.Tensor(x_bf16, cpu_scalar_from_cpu_op, alpha=2.0).cpu(),
    },
    "int32": {
        "literal": torch.ops.aten.add.Tensor(x_int, cpu_int_scalar, alpha=3).cpu(),
    },
}
""")
        self._assert_match(r_off["fp32"], r_on["fp32"])
        self._assert_match(r_off["fp16"], r_on["fp16"])
        self._assert_match(r_off["bf16"], r_on["bf16"])
        self._assert_match(r_off["int32"], r_on["int32"])

    def test_binary_tensor_with_cpu_zero_dim_tensor(self):
        """CPU 0-dim tensor operands should follow the BinaryScalar path cleanly."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128, dtype=torch.float32).npu()
y = (torch.rand(4, 128, dtype=torch.float32) + 0.5).npu()
cpu_scalar_literal = torch.tensor(0.25, dtype=torch.float32)
cpu_scalar_from_cpu_op = torch.sigmoid(y.cpu().mean())

literal_mul_inplace = x.clone()
literal_mul_inplace.mul_(cpu_scalar_literal)
cpu_op_div_inplace = y.clone()
cpu_op_div_inplace.div_(cpu_scalar_from_cpu_op)

result = {
    "literal": {
        "mul": torch.mul(x, cpu_scalar_literal).cpu(),
        "div": torch.div(y, cpu_scalar_literal).cpu(),
        "mul_": literal_mul_inplace.cpu(),
        "eq": torch.eq(x, cpu_scalar_literal).cpu(),
        "gt": torch.gt(x, cpu_scalar_literal).cpu(),
        "maximum": torch.maximum(x, cpu_scalar_literal).cpu(),
        "minimum": torch.minimum(x, cpu_scalar_literal).cpu(),
    },
    "cpu_op": {
        "scalar": cpu_scalar_from_cpu_op,
        "mul": torch.mul(x, cpu_scalar_from_cpu_op).cpu(),
        "div": torch.div(y, cpu_scalar_from_cpu_op).cpu(),
        "div_": cpu_op_div_inplace.cpu(),
        "eq": torch.eq(x, cpu_scalar_from_cpu_op).cpu(),
        "gt": torch.gt(x, cpu_scalar_from_cpu_op).cpu(),
        "maximum": torch.maximum(x, cpu_scalar_from_cpu_op).cpu(),
        "minimum": torch.minimum(x, cpu_scalar_from_cpu_op).cpu(),
    },
}
""")
        self._assert_match(r_off, r_on)

    def test_binary_inplace(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
y = torch.randn(4, 128)
y_pos = torch.rand(4, 128) + 0.1

x1 = x.clone().npu(); x1.add_(y.npu())
x2 = x.clone().npu(); x2.sub_(y.npu())
x3 = x.clone().npu(); x3.mul_(y.npu())
x4 = x.clone().npu(); x4.div_(y_pos.npu())

result = {
    "add_": x1.cpu(),
    "sub_": x2.cpu(),
    "mul_": x3.cpu(),
    "div_": x4.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_pow_tensor_scalar(self):
        r_off, r_on = compare_dvm_on_off("""
x_fp32 = torch.randn(4, 128, dtype=torch.float32).npu()
x_fp16 = torch.randn(4, 128, dtype=torch.float16).npu()
x_bf16 = torch.randn(4, 128, dtype=torch.float32).bfloat16().npu()
x_pos = (torch.rand(4, 128, dtype=torch.float32) + 0.1).npu()  # for fractional exp

result = {
    "fp32": {
        "sq":     torch.pow(x_fp32, 2).cpu(),
        "cube":   torch.pow(x_fp32, 3).cpu(),
        "neg1":   torch.pow(x_pos, -1).cpu(),
        "half":   torch.pow(x_pos, 0.5).cpu(),
        "double": torch.pow(x_fp32, 2.0).cpu(),
    },
    "fp16": {
        "sq":   torch.pow(x_fp16, 2).cpu(),
        "cube": torch.pow(x_fp16, 3).cpu(),
    },
    "bf16": {
        "sq":   torch.pow(x_bf16, 2).cpu(),
        "cube": torch.pow(x_bf16, 3).cpu(),
    },
}
""")
        self._assert_match(r_off["fp32"], r_on["fp32"], atol=1e-5)
        # fp16/bf16: order-of-operation rounding drift is normal
        self._assert_match(r_off["fp16"], r_on["fp16"], atol=1e-2)
        self._assert_match(r_off["bf16"], r_on["bf16"], atol=1e-1)

    def test_pow_tensor_tensor(self):
        r_off, r_on = compare_dvm_on_off("""
x_pos = torch.rand(4, 128, dtype=torch.float32) + 0.5  # positive base to avoid NaN
e = torch.rand(4, 128, dtype=torch.float32) + 0.5

result = {
    "fp32": torch.pow(x_pos.npu(), e.npu()).cpu(),
    "fp16": torch.pow(x_pos.half().npu(), e.half().npu()).cpu(),
    "bf16": torch.pow(x_pos.bfloat16().npu(), e.bfloat16().npu()).float().cpu(),
}
""")
        self._assert_match(r_off["fp32"], r_on["fp32"], atol=1e-5)
        self._assert_match(r_off["fp16"], r_on["fp16"], atol=1e-2)
        self._assert_match(r_off["bf16"], r_on["bf16"], atol=1e-1)

    def test_pow_inplace(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
x_pos = torch.rand(4, 128) + 0.5
e = torch.rand(4, 128) + 0.5

a = x.clone().npu();     a.pow_(2)
b = x.clone().npu();     b.pow_(3)
c = x_pos.clone().npu(); c.pow_(e.npu())

result = {"scalar_sq": a.cpu(), "scalar_cube": b.cpu(), "tensor_exp": c.cpu()}
""")
        self._assert_match(r_off, r_on, atol=1e-5)

    def test_floor_divide_tensor(self):
        r_off, r_on = compare_dvm_on_off("""
x_fp32 = (torch.randn(4, 128, dtype=torch.float32) * 10).npu()
y_fp32 = (torch.rand(4, 128, dtype=torch.float32) * 5 + 0.5).npu()
x_fp16 = (torch.randn(4, 128, dtype=torch.float32) * 10).half().npu()
y_fp16 = (torch.rand(4, 128, dtype=torch.float32) * 5 + 0.5).half().npu()
x_bf16 = (torch.randn(4, 128, dtype=torch.float32) * 10).bfloat16().npu()
y_bf16 = (torch.rand(4, 128, dtype=torch.float32) * 5 + 0.5).bfloat16().npu()

result = {
    "fp32": torch.floor_divide(x_fp32, y_fp32).cpu(),
    "fp16": torch.floor_divide(x_fp16, y_fp16).cpu(),
    "bf16": torch.floor_divide(x_bf16, y_bf16).float().cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_floor_divide_scalar(self):
        r_off, r_on = compare_dvm_on_off("""
x_fp32 = (torch.randn(4, 128, dtype=torch.float32) * 10).npu()
x_fp16 = (torch.randn(4, 128, dtype=torch.float32) * 10).half().npu()
x_bf16 = (torch.randn(4, 128, dtype=torch.float32) * 10).bfloat16().npu()

result = {
    "fp32_int": torch.floor_divide(x_fp32, 3).cpu(),
    "fp32_float": torch.floor_divide(x_fp32, 2.5).cpu(),
    "fp32_neg": torch.floor_divide(x_fp32, -1.5).cpu(),
    "fp16": torch.floor_divide(x_fp16, 2.5).cpu(),
    "bf16": torch.floor_divide(x_bf16, 2.5).float().cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_floor_divide_inplace(self):
        r_off, r_on = compare_dvm_on_off("""
x = (torch.randn(4, 128) * 10)
y = (torch.rand(4, 128) * 5 + 0.5)

a = x.clone().npu(); a.floor_divide_(y.npu())
b = x.clone().npu(); b.floor_divide_(3.5)
c = x.clone().npu(); c.floor_divide_(2)

result = {"tensor_div": a.cpu(), "scalar_float": b.cpu(), "scalar_int": c.cpu()}
""")
        self._assert_match(r_off, r_on)

    def test_floor_divide_out(self):
        r_off, r_on = compare_dvm_on_off("""
x = (torch.randn(4, 128) * 10).npu()
y = (torch.rand(4, 128) * 5 + 0.5).npu()
out = torch.empty(4, 128).npu()
torch.floor_divide(x, y, out=out)
result = out.cpu()
""")
        self._assert_match(r_off, r_on)

    def test_floor_divide_broadcast(self):
        """Broadcast: (B, S) // (S,) and (S,) // (B, S)."""
        r_off, r_on = compare_dvm_on_off("""
x = (torch.randn(4, 128) * 10).npu()
y_row = (torch.rand(128) * 5 + 0.5).npu()
y_col = (torch.rand(4, 1) * 5 + 0.5).npu()

result = {
    "broadcast_row": torch.floor_divide(x, y_row).cpu(),
    "broadcast_col": torch.floor_divide(x, y_col).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_floor_divide_fused(self):
        """Fusion with adjacent elementwise ops — `floor_div(a*b, y)` etc."""
        r_off, r_on = compare_dvm_on_off("""
a = torch.randn(4, 128).npu(); b = torch.randn(4, 128).npu()
y = (torch.rand(4, 128) + 0.5).npu()

result = {
    "mul_then_floor_div": torch.floor_divide(a * b, y).cpu(),
    "floor_div_then_add": (torch.floor_divide(a * 5, y) + b).cpu(),
}
""")
        self._assert_match(r_off, r_on)


class TestDvmSelectOps(_DvmTestBase):
    """Select ops: where (GPT2-style causal masking pattern)."""

    def test_where_basic(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
y = torch.full((4, 128), -1e4)
cond = x > 0

result = {
    "fp32": torch.where(cond.npu(), x.npu(), y.npu()).cpu(),
    "fp16": torch.where(cond.npu(), x.half().npu(), y.half().npu()).cpu(),
    "bf16": torch.where(cond.npu(), x.bfloat16().npu(), y.bfloat16().npu()).float().cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_where_broadcast(self):
        """0-dim `other` and broadcast cond — the HF GPT2 causal mask pattern."""
        r_off, r_on = compare_dvm_on_off("""
b, h, q, k = 2, 4, 8, 8
scores = torch.randn(b, h, q, k)
causal = torch.ones(q, k, dtype=torch.bool).tril()  # [q,k] mask broadcasts to [b,h,q,k]
mask_value_fp32 = torch.tensor(torch.finfo(torch.float32).min, dtype=torch.float32)
mask_value_fp16 = torch.tensor(torch.finfo(torch.float16).min, dtype=torch.float16)

result = {
    "fp32": torch.where(causal.npu(), scores.npu(), mask_value_fp32.npu()).cpu(),
    "fp16": torch.where(causal.npu(), scores.half().npu(), mask_value_fp16.npu()).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_where_fused_with_pow_div(self):
        """Covers the softmax-prelude fusion path: `where(cond, scores/d, -inf)` with adjacent pow."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(2, 4, 8, 8)
cond = torch.ones(8, 8, dtype=torch.bool).tril()
mask_value = torch.tensor(-1e4, dtype=torch.float32)
result = torch.where(cond.npu(), torch.pow(x.npu(), 2) / 8.0, mask_value.npu()).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_where_out(self):
        """where.self_out — user-provided output tensor."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
y = torch.full((4, 128), -1e4)
cond = x > 0

out_fp32 = torch.empty(4, 128, dtype=torch.float32).npu()
torch.where(cond.npu(), x.npu(), y.npu(), out=out_fp32)

out_fp16 = torch.empty(4, 128, dtype=torch.float16).npu()
torch.where(cond.npu(), x.half().npu(), y.half().npu(), out=out_fp16)

result = {"fp32": out_fp32.cpu(), "fp16": out_fp16.cpu()}
""")
        self._assert_match(r_off, r_on)


class TestDvmComparisonOps(_DvmTestBase):
    """Comparison ops: eq, ne, gt, ge, lt, le, maximum, minimum."""

    def test_comparison_ops(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
y = torch.randn(4, 128)

result = {
    "eq_scalar": torch.eq(x.npu(), 0.0).cpu(),
    "eq_tensor": torch.eq(x.npu(), x.npu()).cpu(),
    "ne": torch.ne(x.npu(), y.npu()).cpu(),
    "gt": torch.gt(x.npu(), 0.0).cpu(),
    "ge": torch.ge(x.npu(), y.npu()).cpu(),
    "lt": torch.lt(x.npu(), 0.0).cpu(),
    "le": torch.le(x.npu(), y.npu()).cpu(),
    "maximum": torch.maximum(x.npu(), y.npu()).cpu(),
    "minimum": torch.minimum(x.npu(), y.npu()).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_abs_eq_inf_without_inf(self):
        """abs -> eq(inf) should stay correct when input does not contain inf."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.tensor(-3.5, dtype=torch.float32).npu()
result = torch.eq(torch.abs(x), float("inf")).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_abs_eq_inf_with_inf(self):
        """abs -> eq(inf) should stay correct when input contains inf."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.tensor(float("-inf"), dtype=torch.float32).npu()
result = torch.eq(torch.abs(x), float("inf")).cpu()
""")
        self._assert_match(r_off, r_on)


class TestDvmActivationOps(_DvmTestBase):
    """Activation ops: sigmoid, tanh, gelu, relu, silu, leaky_relu (forward and backward)."""

    def test_activation_forward(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)

result = {
    "sigmoid": torch.sigmoid(x.npu()).cpu(),
    "gelu_tanh": torch.nn.functional.gelu(x.npu(), approximate="tanh").cpu(),
    "gelu_none": torch.nn.functional.gelu(x.npu(), approximate="none").cpu(),
    "relu": torch.relu(x.npu()).cpu(),
    "silu": torch.nn.functional.silu(x.npu()).cpu(),
    "tanh": torch.tanh(x.npu()).cpu(),
}
""")
        # gelu tanh approximation may differ by ~1 ULP between DVM and non-DVM kernels
        self._assert_match(r_off, r_on, atol=5e-7)

    def test_activation_backward(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.linspace(-3.0, 3.0, steps=4 * 128, dtype=torch.float32).reshape(4, 128)
grad = torch.linspace(-1.5, 1.5, steps=4 * 128, dtype=torch.float32).reshape(4, 128)
x_npu = x.npu()
grad_npu = grad.npu()
sigmoid_out = torch.sigmoid(x_npu)
tanh_out = torch.tanh(x_npu)

result = {
    "sigmoid_backward": torch.ops.aten.sigmoid_backward.default(grad_npu, sigmoid_out).cpu(),
    "tanh_backward": torch.ops.aten.tanh_backward.default(grad_npu, tanh_out).cpu(),
    "gelu_backward": torch.ops.aten.gelu_backward.default(grad_npu, x_npu, approximate="tanh").cpu(),
    "silu_backward": torch.ops.aten.silu_backward.default(grad_npu, x_npu).cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-4)

    def test_leaky_relu_ops(self):
        r_off, r_on = compare_dvm_on_off("""
base = np.array(
    [-8.0, -2.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 2.0, 8.0],
    dtype=np.float32,
)
x_np = np.tile(base, int(np.ceil((4 * 128) / base.size)))[: 4 * 128].reshape(4, 128)
x_fp16_np = np.tile(base * 0.25, int(np.ceil((4 * 128) / base.size)))[: 4 * 128].reshape(4, 128).astype(np.float16)

x = torch.from_numpy(x_np)
x_fp16 = torch.from_numpy(x_fp16_np)
x_inplace = x.clone().npu()
x_inplace_zero = x_fp16.clone().npu()
torch.nn.functional.leaky_relu(x_inplace, negative_slope=0.2, inplace=True)
torch.nn.functional.leaky_relu(x_inplace_zero, negative_slope=0.0, inplace=True)

result = {
    "default": torch.nn.functional.leaky_relu(x.npu()).cpu(),
    "slope": torch.nn.functional.leaky_relu(x.npu(), negative_slope=0.2).cpu(),
    "fp16_slope": torch.nn.functional.leaky_relu(x_fp16.npu(), negative_slope=0.125).cpu(),
    "inplace": x_inplace.cpu(),
    "inplace_zero": x_inplace_zero.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_relu_inplace(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
x_npu = x.clone().npu()
x_npu.relu_()
result = x_npu.cpu()
""")
        self._assert_match(r_off, r_on)

    def test_activation_boundary_values(self):
        """Boundary-heavy activation inputs should match ACL-aligned behavior."""
        r_off, r_on = compare_dvm_on_off("""
base = np.array(
    [-1000.0, -100.0, -20.0, -10.0, -8.8, -8.7, -5.0, -1.0, -1e-3,
     0.0, 1e-3, 1.0, 5.0, 8.7, 8.8, 10.0, 20.0, 100.0, 1000.0],
    dtype=np.float32,
)
x_np = np.tile(base, int(np.ceil((4 * 128) / base.size)))[: 4 * 128].reshape(4, 128)
x = torch.from_numpy(x_np)
x_tanh_inplace = x.clone().npu()
x_tanh_inplace.tanh_()

gelu_base = np.array(
    [-100.0, -20.0, -10.0, -8.8, -8.7, -5.0, -1.0, -1e-3,
     0.0, 1e-3, 1.0, 5.0, 8.7, 8.8, 10.0, 20.0, 100.0],
    dtype=np.float32,
)
gelu_x_np = np.tile(gelu_base, int(np.ceil((4 * 128) / gelu_base.size)))[: 4 * 128].reshape(4, 128)
grad_np = np.linspace(-1.5, 1.5, num=4 * 128, dtype=np.float32).reshape(4, 128)
x_gelu_npu = torch.from_numpy(gelu_x_np).npu()
grad_npu = torch.from_numpy(grad_np).npu()

result = {
    "tanh_fp32": torch.tanh(x.npu()).cpu(),
    "tanh_fp16": torch.tanh(x.npu().to(torch.float16)).cpu(),
    "tanh_bf16": torch.tanh(x.npu().to(torch.bfloat16)).to(torch.float32).cpu(),
    "tanh_inplace": x_tanh_inplace.cpu(),
    "gelu_tanh_fp32": torch.nn.functional.gelu(x.npu(), approximate="tanh").cpu(),
    "gelu_none_fp32": torch.nn.functional.gelu(x.npu(), approximate="none").cpu(),
    "gelu_backward_tanh": torch.ops.aten.gelu_backward.default(
        grad_npu, x_gelu_npu, approximate="tanh"
    ).cpu(),
}
""")
        self._assert_match(r_off["tanh_fp32"], r_on["tanh_fp32"], atol=5e-7)
        self._assert_match(r_off["tanh_inplace"], r_on["tanh_inplace"], atol=5e-7)
        self._assert_match(r_off["tanh_fp16"], r_on["tanh_fp16"], atol=5e-7)
        self._assert_match(r_off["tanh_bf16"], r_on["tanh_bf16"], atol=5e-7)
        self._assert_match(r_off["gelu_tanh_fp32"], r_on["gelu_tanh_fp32"], atol=5e-7)
        self._assert_match(r_off["gelu_none_fp32"], r_on["gelu_none_fp32"], atol=5e-7)
        self._assert_match(r_off["gelu_backward_tanh"], r_on["gelu_backward_tanh"], atol=1e-5)

    def test_tanh_dtypes(self):
        """tanh is decomposed via exp; verify fp16/bf16 inputs stay within tolerance."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)

result = {
    "tanh_fp16": torch.tanh(x.npu().to(torch.float16)).cpu(),
    "tanh_bf16": torch.tanh(x.npu().to(torch.bfloat16)).to(torch.float32).cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-3)

    def test_tanh_fused(self):
        """tanh fused with binary ops — a common pattern (e.g. gating)."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128).npu()
y = torch.randn(4, 128).npu()

result = {
    "tanh_of_sum": torch.tanh(x + y).cpu(),
    "mul_tanh": (x * torch.tanh(y)).cpu(),
}
""")
        # tanh decomposition via 1 - 2/(exp(2x)+1) — ~1 ULP drift vs native kernel
        self._assert_match(r_off, r_on, atol=5e-7)


class TestDvmSwiGLUOps(_DvmTestBase):
    """SwiGLU ops: npu_swiglu (forward).

    npu_swiglu(x, dim) splits x into two halves a, b along dim and computes
    silu(a) * b. Implemented via DVM's ViewInput (strided Load) so the two
    halves are read from x's storage without an explicit chunk + .contiguous().
    Backward (npu_swiglu_backward) is not in DVM because it requires strided
    Store to write [grad_a, grad_b] into one [..., 2N] tensor.
    """

    def test_swiglu_basic(self):
        r_off, r_on = compare_dvm_on_off("""
x_fp32 = torch.randn(4, 256).npu()
x_fp16 = torch.randn(2, 8, 256).half().npu()
x_bf16 = torch.randn(2, 8, 256).bfloat16().npu()

result = {
    "fp32": torch_npu.npu_swiglu(x_fp32, dim=-1).cpu(),
    "fp16": torch_npu.npu_swiglu(x_fp16, dim=-1).cpu(),
    "bf16": torch_npu.npu_swiglu(x_bf16, dim=-1).float().cpu(),
}
""")
        # fp32 path differs by ~1 ULP (2.4e-7) due to op ordering inside silu math
        self._assert_match(r_off, r_on, atol=5e-7)

    def test_swiglu_default_dim(self):
        """Default dim=-1 should match explicit dim=-1."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(2, 4, 128).half().npu()
result = {
    "default": torch_npu.npu_swiglu(x).cpu(),
    "explicit": torch_npu.npu_swiglu(x, dim=-1).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_swiglu_inner_dim(self):
        """SwiGLU along inner dim (not last) — strided ViewLoad pattern is non-trivial."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 256, 8).npu()      # split along dim=1 (size 256 → 128 + 128)
result = torch_npu.npu_swiglu(x, dim=1).cpu()
""")
        self._assert_match(r_off, r_on, atol=1e-6)

    def test_swiglu_shapes(self):
        """Cover 2D / 3D / 4D inputs."""
        r_off, r_on = compare_dvm_on_off("""
x_2d = torch.randn(8, 64).npu()
x_3d = torch.randn(2, 8, 64).npu()
x_4d = torch.randn(2, 4, 8, 64).npu()
result = {
    "2d": torch_npu.npu_swiglu(x_2d, dim=-1).cpu(),
    "3d": torch_npu.npu_swiglu(x_3d, dim=-1).cpu(),
    "4d": torch_npu.npu_swiglu(x_4d, dim=-1).cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=5e-7)

    def test_swiglu_after_matmul(self):
        """LLaMA / Qwen FFN pattern: gate_up Linear → SwiGLU → down Linear.
        Verifies SwiGLU works correctly with matmul outputs as input."""
        r_off, r_on = compare_dvm_on_off("""
B, S, D = 2, 8, 64
x = torch.randn(B, S, D).half().npu()
w_gate_up = torch.randn(D, 2 * D).half().npu() * 0.02
h = x @ w_gate_up                           # [B, S, 2*D] from matmul
result = torch_npu.npu_swiglu(h, dim=-1).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_swiglu_chained_elementwise(self):
        """SwiGLU output feeding into elementwise ops — checks DVM fusion across boundary."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 8, 128).npu()
y = torch_npu.npu_swiglu(x, dim=-1)
result = {
    "scaled":   (y * 2.0).cpu(),
    "with_bias":(y + torch.randn(64).npu()).cpu(),
    "abs":      torch.abs(y).cpu(),
}
""")
        # Downstream * 2.0 amplifies the upstream 1-ULP swiglu drift to ~2 ULP
        self._assert_match(r_off, r_on, atol=2e-6)

    def test_swiglu_non_contig_input(self):
        """Non-contiguous self should fall back to op_api gracefully (InputCheck rejects).
        DVM-on and DVM-off must still produce identical results."""
        r_off, r_on = compare_dvm_on_off("""
x_full = torch.randn(8, 4, 128).npu()
x = x_full.transpose(0, 1)                 # non-contig view, shape [4, 8, 128]
assert not x.is_contiguous()
result = torch_npu.npu_swiglu(x, dim=-1).cpu()
""")
        self._assert_match(r_off, r_on)


class TestDvmAclgraphCoexistence(_DvmTestBase):
    """DVM + aclgraph (NPUGraph) capture/replay coexistence.

    aclgraph captures ACL kernel launches on a stream. DVM Flush eventually emits
    standard aclrtLaunchKernel calls that aclgraph records normally. The flush
    happens automatically inside capture_end() because NPUStream::stream() →
    aclrtStream implicit conversion calls MakeSureQueueEmpty() → LazyFusionFlush().

    Constraints:
      - TASK_QUEUE_ENABLE must be 1 (aclgraph rejects 2; DVM rejects 0)
      - capture must run on a non-default stream (aclgraph requirement)

    Each test runs in a subprocess with both env vars forced; verifies the
    captured graph replays produce outputs matching eager execution.
    """

    @staticmethod
    def _run_capture(body):
        """Spawn subprocess with TASK_QUEUE_ENABLE=1 + DVM on, run capture+replay code,
        return tensor of (max_diff_per_replay) for the assertion."""
        import os
        import subprocess
        import sys
        import tempfile
        env = os.environ.copy()
        env.pop("ASCEND_LAZY_FUSION_FLAGS", None)
        env["TASK_QUEUE_ENABLE"] = "1"
        env["TORCH_NPU_LAZY_FUSION"] = "True"
        with tempfile.TemporaryDirectory() as tmp:
            save = os.path.join(tmp, "diffs.pt")
            full_code = (
                "import torch, torch_npu\n"
                "torch.manual_seed(42)\n"
                "device = 'npu:0'\n"
                "torch.npu.set_device(0)\n"
                "s = torch.npu.Stream()\n"
                f"{body}\n"
                f"torch.save(diffs, {save!r})\n"
            )
            r = subprocess.run([sys.executable, "-c", full_code],
                               env=env, capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                raise RuntimeError(f"aclgraph subprocess failed:\n{r.stderr[-500:]}")
            import torch
            return torch.load(save, weights_only=False)

    def test_aclgraph_swiglu(self):
        """Capture a single npu_swiglu, replay with new inputs, verify match eager."""
        diffs = self._run_capture("""
with torch.npu.stream(s):
    x_in = torch.empty(2, 8, 256, dtype=torch.float16, device=device)
    for _ in range(3): torch_npu.npu_swiglu(x_in, dim=-1)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out = torch_npu.npu_swiglu(x_in, dim=-1)
    ds = []
    for _ in range(5):
        xn = torch.randn(2, 8, 256, dtype=torch.float16, device=device)
        ref = torch_npu.npu_swiglu(xn, dim=-1)
        x_in.copy_(xn); g.replay(); torch.npu.synchronize()
        ds.append((ref.float() - out.float()).abs().max().item())
diffs = torch.tensor(ds)
""")
        self.assertTrue((diffs < 1e-3).all().item(), f"diffs: {diffs.tolist()}")

    def test_aclgraph_long_chain(self):
        """30+ DVM ops in capture force multiple intermediate flushes; all must be recorded."""
        diffs = self._run_capture("""
with torch.npu.stream(s):
    x_in = torch.empty(4, 256, dtype=torch.float16, device=device)
    def chain(t):
        for _ in range(30): t = t * 1.001 + 0.001
        return t
    for _ in range(3): chain(x_in)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out = chain(x_in)
    ds = []
    for _ in range(3):
        xn = torch.randn(4, 256, dtype=torch.float16, device=device)
        ref = chain(xn)
        x_in.copy_(xn); g.replay(); torch.npu.synchronize()
        ds.append((ref.float() - out.float()).abs().max().item())
diffs = torch.tensor(ds)
""")
        self.assertTrue((diffs < 5e-2).all().item(), f"diffs: {diffs.tolist()}")

    def test_aclgraph_attention_pattern(self):
        """Full attention block: matmul → where → softmax → matmul (mixed DVM + aclnn)."""
        diffs = self._run_capture("""
B, H, S = 2, 4, 16
with torch.npu.stream(s):
    q_in = torch.empty(B, H, S, 32, dtype=torch.float16, device=device)
    k_in = torch.empty(B, H, 32, S, dtype=torch.float16, device=device)
    v_in = torch.empty(B, H, S, 32, dtype=torch.float16, device=device)
    causal = torch.ones(S, S, dtype=torch.bool, device=device).tril()
    mv = torch.tensor(torch.finfo(torch.float16).min, dtype=torch.float16, device=device)
    def attn(q, k, v):
        s_ = q @ k * (32 ** -0.5)
        s_ = torch.where(causal, s_, mv)
        return torch.softmax(s_, dim=-1) @ v
    for _ in range(3): attn(q_in, k_in, v_in)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out = attn(q_in, k_in, v_in)
    ds = []
    for _ in range(3):
        qn = torch.randn(B, H, S, 32, dtype=torch.float16, device=device)
        kn = torch.randn(B, H, 32, S, dtype=torch.float16, device=device)
        vn = torch.randn(B, H, S, 32, dtype=torch.float16, device=device)
        ref = attn(qn, kn, vn)
        q_in.copy_(qn); k_in.copy_(kn); v_in.copy_(vn)
        g.replay(); torch.npu.synchronize()
        ds.append((ref.float() - out.float()).abs().max().item())
diffs = torch.tensor(ds)
""")
        self.assertTrue((diffs < 1e-2).all().item(), f"diffs: {diffs.tolist()}")

    def test_aclgraph_multi_graph(self):
        """Multiple independent NPUGraphs in same process — interleaved replay."""
        diffs = self._run_capture("""
with torch.npu.stream(s):
    x_in = torch.empty(4, 128, dtype=torch.float16, device=device)
    for _ in range(3): torch.abs(x_in); torch.neg(x_in)
    torch.npu.synchronize()
    g1, g2 = torch.npu.NPUGraph(), torch.npu.NPUGraph()
    with torch.npu.graph(g1):
        out1 = torch.abs(x_in) * 2.0
    with torch.npu.graph(g2):
        out2 = torch.neg(x_in) + 1.0
    ds = []
    for _ in range(3):
        xn = torch.randn(4, 128, dtype=torch.float16, device=device)
        r1 = torch.abs(xn) * 2.0
        r2 = torch.neg(xn) + 1.0
        x_in.copy_(xn)
        g2.replay(); g1.replay(); g2.replay()  # interleaved order
        torch.npu.synchronize()
        ds.append(max((r1.float() - out1.float()).abs().max().item(),
                      (r2.float() - out2.float()).abs().max().item()))
diffs = torch.tensor(ds)
""")
        self.assertTrue((diffs < 1e-3).all().item(), f"diffs: {diffs.tolist()}")

    def test_aclgraph_replay_stability(self):
        """100 replays with different inputs — verify deterministic, no drift."""
        diffs = self._run_capture("""
with torch.npu.stream(s):
    x_in = torch.empty(4, 128, dtype=torch.float16, device=device)
    for _ in range(3): torch_npu.npu_swiglu(x_in, dim=-1)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out = torch_npu.npu_swiglu(x_in, dim=-1)
    max_d = 0.0
    for _ in range(100):
        xn = torch.randn(4, 128, dtype=torch.float16, device=device)
        ref = torch_npu.npu_swiglu(xn, dim=-1)
        x_in.copy_(xn); g.replay(); torch.npu.synchronize()
        max_d = max(max_d, (ref.float() - out.float()).abs().max().item())
diffs = torch.tensor([max_d])
""")
        self.assertTrue((diffs < 1e-3).all().item(), f"max_diff over 100 replays: {diffs.item()}")


class TestDvmReduceOps(_DvmTestBase):
    """Reduce ops: sum (all, dim, multi-dim)."""

    def test_reduce_ops(self):
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(2, 4, 8)

result = {
    "sum_all": torch.sum(x.npu()).cpu(),
    "sum_dim1": torch.sum(x.npu(), dim=1, keepdim=True).cpu(),
    "sum_multi": torch.sum(x.npu(), dim=[0, 2]).cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-4)


class TestDvmMatmulOps(_DvmTestBase):
    """MatMul ops: mm, bmm, matmul, addmm."""

    def test_matmul_ops(self):
        r_off, r_on = compare_dvm_on_off("""
m, k, n = 1024, 2048, 1024
x = torch.randn(m, k, dtype=torch.float16) * 0.1
y = torch.randn(k, n, dtype=torch.float16) * 0.1
bx = torch.randn(2, m, k, dtype=torch.float16) * 0.1
by = torch.randn(2, k, n, dtype=torch.float16) * 0.1

result = {
    "mm": torch.mm(x.npu(), y.npu()).cpu(),
    "bmm": torch.bmm(bx.npu(), by.npu()).cpu(),
    "matmul": torch.matmul(x.npu(), y.npu()).cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-3)

    def test_addmm_ops(self):
        r_off, r_on = compare_dvm_on_off("""
m, k, n = 512, 2048, 1024
def np_tensor(shape, np_type):
    return np.random.normal(0, 0.01, shape).astype(np_type)

def torch_tensor(x, data_type=None):
    tensor = torch.from_numpy(x)
    if data_type == "bfloat16":
        tensor = tensor.bfloat16()
    return tensor.npu()

x_npu = torch_tensor(np_tensor((m, k), np.float16))
w_npu = torch_tensor(np_tensor((k, n), np.float16))
x_nc_npu = torch_tensor(np_tensor((k, m), np.float16)).t()
wt_npu = torch_tensor(np_tensor((n, k), np.float16)).t()
bias_1d_npu = torch_tensor(np_tensor((n,), np.float16))
bias_1d_fp32_npu = torch_tensor(np_tensor((n,), np.float32))
self_2d_npu = torch_tensor(np_tensor((m, n), np.float16))
self_2d_fp32_npu = torch_tensor(np_tensor((m, n), np.float32))
self_row_npu = torch_tensor(np_tensor((1, n), np.float16))
self_row_fp32_npu = torch_tensor(np_tensor((1, n), np.float32))
self_col_npu = torch_tensor(np_tensor((m, 1), np.float16))
self_nc_npu = torch_tensor(np_tensor((n, m), np.float16)).t()

xbf16_npu = torch_tensor(np_tensor((m, k), np.float32), "bfloat16")
wbf16_npu = torch_tensor(np_tensor((k, n), np.float32), "bfloat16")
self_bf16_npu = torch_tensor(np_tensor((m, n), np.float32), "bfloat16")
self_bf16_fp32_npu = torch_tensor(np_tensor((m, n), np.float32))

result = {
    "fp16_inputs": {
        "self_1d_same_dtype_alpha1_beta1": torch.addmm(bias_1d_npu, x_npu, w_npu).cpu(),
        "self_1d_fp32_alpha1_beta1": torch.addmm(bias_1d_fp32_npu, x_npu, w_npu).cpu(),
        "self_1d_same_dtype_alpha_other_beta0": torch.addmm(bias_1d_npu, x_npu, wt_npu, beta=0, alpha=1.25).cpu(),
        "self_1d_fp32_alpha_other_beta_other": torch.addmm(bias_1d_fp32_npu, x_npu, w_npu, beta=0.5, alpha=1.25).cpu(),
        "self_2d_full_same_dtype_alpha1_beta1": torch.addmm(self_2d_npu, x_npu, w_npu).cpu(),
        "self_2d_full_fp32_alpha_other_beta1": torch.addmm(self_2d_fp32_npu, x_npu, w_npu, beta=1, alpha=1.25).cpu(),
        "self_2d_row_same_dtype_alpha1_beta0": torch.addmm(self_row_npu, x_npu, wt_npu, beta=0, alpha=1).cpu(),
        "self_2d_row_fp32_alpha1_beta_other": torch.addmm(self_row_fp32_npu, x_npu, w_npu, beta=2, alpha=1).cpu(),
        "self_2d_col_same_dtype_alpha_other_beta_other": torch.addmm(self_col_npu, x_npu, wt_npu, beta=2, alpha=1.25).cpu(),
        "mat1_mat2_noncontiguous": torch.addmm(self_2d_npu, x_nc_npu, wt_npu, beta=0.5, alpha=1.25).cpu(),
        "self_noncontiguous_2d": torch.addmm(self_nc_npu, x_npu, w_npu, beta=1, alpha=1).cpu(),
        "relu_chain": torch.relu(torch.addmm(self_row_npu, x_npu, w_npu, beta=1, alpha=1.25)).cpu(),
    },
    "bf16_inputs": {
        "self_bf16_same_dtype_alpha_other_beta_other": torch.addmm(self_bf16_npu, xbf16_npu, wbf16_npu, beta=0.5, alpha=1.25).cpu(),
        "self_bf16_fp32_alpha1_beta1": torch.addmm(self_bf16_fp32_npu, xbf16_npu, wbf16_npu).cpu(),
    },
}
""")
        self._assert_match(r_off["fp16_inputs"], r_on["fp16_inputs"], atol=1e-3)
        self._assert_match(r_off["bf16_inputs"], r_on["bf16_inputs"], atol=4e-3)


class TestDvmForeachOps(_DvmTestBase):
    """Foreach ops: sqrt, mul, add, div, addcmul, addcdiv."""

    def test_foreach_ops(self):
        r_off, r_on = compare_dvm_on_off("""
ts = [torch.randn(4, 128) for _ in range(4)]
ts_pos = [torch.rand(4, 128) + 0.1 for _ in range(4)]
scalars = [1.5, 2.0, 0.5, 3.0]

# foreach_sqrt
sqrt_in = [t.clone().npu() for t in ts_pos]
sqrt_out = torch._foreach_sqrt(sqrt_in)

# foreach_sqrt_
sqrt_in2 = [t.clone().npu() for t in ts_pos]
torch._foreach_sqrt_(sqrt_in2)

# foreach_mul_
mul_in = [t.clone().npu() for t in ts]
torch._foreach_mul_(mul_in, 2.0)

# foreach_add_
add_in = [t.clone().npu() for t in ts]
torch._foreach_add_(add_in, 1.0)

# foreach_div_ scalar
div_in = [t.clone().npu() for t in ts]
torch._foreach_div_(div_in, 3.0)

# foreach_div_ scalar list
div_in2 = [t.clone().npu() for t in ts]
torch._foreach_div_(div_in2, scalars)

# foreach_addcmul_
cm_in = [t.clone().npu() for t in ts]
cm_t1 = [t.clone().npu() for t in ts]
cm_t2 = [t.clone().npu() for t in ts]
torch._foreach_addcmul_(cm_in, cm_t1, cm_t2, value=0.5)

# foreach_addcdiv_
cd_in = [t.clone().npu() for t in ts]
cd_t1 = [t.clone().npu() for t in ts]
cd_t2 = [t.clone().npu() for t in ts_pos]
torch._foreach_addcdiv_(cd_in, cd_t1, cd_t2, value=0.5)

# foreach_addcdiv_ scalar list
cd_in2 = [t.clone().npu() for t in ts]
cd_t1_2 = [t.clone().npu() for t in ts]
cd_t2_2 = [t.clone().npu() for t in ts_pos]
torch._foreach_addcdiv_(cd_in2, cd_t1_2, cd_t2_2, scalars)

result = {
    "sqrt": [t.cpu() for t in sqrt_out],
    "sqrt_": [t.cpu() for t in sqrt_in2],
    "mul_": [t.cpu() for t in mul_in],
    "add_": [t.cpu() for t in add_in],
    "div_scalar": [t.cpu() for t in div_in],
    "div_scalarlist": [t.cpu() for t in div_in2],
    "addcmul_": [t.cpu() for t in cm_in],
    "addcdiv_": [t.cpu() for t in cd_in],
    "addcdiv_scalarlist_": [t.cpu() for t in cd_in2],
}
""")
        self._assert_match(r_off, r_on)


class TestDvmDtypes(_DvmTestBase):
    """Dtype coverage: fp16, bf16, int32, dtype cast."""

    def test_dtypes(self):
        r_off, r_on = compare_dvm_on_off("""
xf16 = torch.randn(4, 128, dtype=torch.float16)
xbf16 = torch.randn(4, 128, dtype=torch.bfloat16)
xi32 = torch.randint(-10, 10, (4, 128), dtype=torch.int32)
yi32 = torch.randint(-10, 10, (4, 128), dtype=torch.int32)

result = {
    "fp16": (xf16.npu() * 2.0 + 1.0).cpu(),
    "bf16": (xbf16.npu() * 2.0 + 1.0).cpu(),
    "int_add": (xi32.npu() + yi32.npu()).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_cast(self):
        r_off, r_on = compare_dvm_on_off("""
torch_type_map = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
    "bool": torch.bool,
}
np_type_map = {
    "float16": np.float16,
    "float32": np.float32,
    "bfloat16": np.float32,
    "int32": np.int32,
    "bool": np.bool_,
}

def gen_input(shape, data_type):
    np_type = np_type_map[data_type]
    if data_type.startswith("int"):
        x = np.random.randint(-100, 100, size=shape).astype(np_type)
    elif data_type == "bool":
        x = np.random.randint(2, size=shape).astype(np_type)
    else:
        x = np.random.normal(0, 1.0, shape).astype(np_type)
    tensor = torch.from_numpy(x)
    if data_type == "bfloat16":
        tensor = tensor.to(torch.bfloat16)
    return tensor.npu()

result = {}
for src_type in ["float16", "float32", "bfloat16", "int32", "bool"]:
    for dst_type in ["float16", "float32", "bfloat16", "int32", "bool"]:
        x0 = gen_input((2, 4), src_type)
        y0 = torch_npu._npu_dtype_cast(x0, torch_type_map[dst_type])
        key = f"{src_type}_to_{dst_type}"
        result[key] = {
            "dtype": str(y0.dtype),
            "value": y0.cpu(),
        }
""")
        self._assert_match(r_off, r_on)

    def test_mixed_dtype_chain(self):
        """fp32 -> fp16 -> matmul -> fp32 -> relu"""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(32, 64)
w = torch.randn(64, 32)
x_half = x.npu().half()
out = torch.mm(x_half, w.npu().half())
out = out.float()
result = (torch.relu(out) * 2.0 + 1.0).cpu()
""")
        self._assert_match(r_off, r_on)


# =============================================================================
# Edge cases
# =============================================================================

class TestDvmEdgeCases(_DvmTestBase):
    """Edge cases: empty, scalar, non-contiguous, large, inplace chain."""

    def test_edge_cases(self):
        r_off, r_on = compare_dvm_on_off("""
# Empty tensor
e1 = torch.randn(0, 4).npu()
e2 = torch.randn(0, 4).npu()
empty_add = (e1 + e2).cpu()

# Scalar tensor
s = torch.tensor(3.14).npu()
t = torch.randn(4, 4).npu()
scalar_add = (s + t).cpu()

# Non-contiguous (transposed)
nc = torch.randn(8, 8).npu().t()
nc_relu = torch.relu(nc).cpu()

# Large tensor
lg1 = torch.randn(1024, 1024).npu()
lg2 = torch.randn(1024, 1024).npu()
large_add = (lg1 + lg2).cpu()

result = {
    "empty_add": empty_add,
    "scalar_add": scalar_add,
    "nc_relu": nc_relu,
    "large_add": large_add,
}
""")
        self._assert_match(r_off, r_on)

    def test_inplace_chain(self):
        """add_ -> mul_ -> relu_ sequence."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128).npu()
x.add_(1.0)
x.mul_(2.0)
x.relu_()
result = x.cpu()
""")
        self._assert_match(r_off, r_on)


# =============================================================================
# Heterogeneous execution scenarios
# =============================================================================

class TestDvmHeterogeneousExecution(_DvmTestBase):
    """Ascend <-> CPU round-trip scenarios around DVM eager fusion."""

    def test_ascend_cpu_ascend_chain(self):
        """A DVM-produced tensor consumed on CPU and moved back to Ascend stays correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(8, 32, dtype=torch.float32).npu()
npu_stage0 = torch.relu(x * 0.5 + 1.0)
cpu_stage0 = torch.sigmoid(npu_stage0.cpu())
cpu_stage1 = torch.nn.functional.softplus(cpu_stage0 - 0.25)
npu_stage1 = cpu_stage1.npu()
out = torch.sqrt(npu_stage1 + npu_stage0)

result = {
    "npu_stage0": npu_stage0.cpu(),
    "cpu_stage0": cpu_stage0,
    "cpu_stage1": cpu_stage1,
    "out": out.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_cpu_reduce_scalar_then_back_to_ascend(self):
        """A CPU reduction result fed back into Ascend broadcast ops should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 32, dtype=torch.float32).npu()
bias = torch.randn(32, dtype=torch.float32).npu()
npu_stage0 = torch.relu(x + bias)
cpu_scale = npu_stage0.cpu().mean(dim=1, keepdim=True)
cpu_gate = torch.tanh(cpu_scale)
out = npu_stage0 * cpu_gate.npu() + bias

result = {
    "npu_stage0": npu_stage0.cpu(),
    "cpu_scale": cpu_scale,
    "cpu_gate": cpu_gate,
    "out": out.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_ascend_cpu_ascend_backward(self):
        """Backward through a CPU/NPU round-trip should stay numerically stable."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(8, 16, dtype=torch.float32)
w = torch.randn(16, 16, dtype=torch.float32)

xn = x.clone().npu().requires_grad_(True)
wn = w.clone().npu().requires_grad_(True)

npu_stage0 = torch.relu(torch.mm(xn, wn))
cpu_stage0 = torch.sigmoid(npu_stage0.cpu())
out = (cpu_stage0.npu() * npu_stage0).sum()
out.backward()

result = {
    "out": out.detach().cpu(),
    "npu_stage0": npu_stage0.detach().cpu(),
    "cpu_stage0": cpu_stage0,
    "x_grad": xn.grad.cpu(),
    "w_grad": wn.grad.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-5)


# =============================================================================
# Alias / view / inplace hazard scenarios
# =============================================================================

class TestDvmAliasAndViewScenarios(_DvmTestBase):
    """Scenarios around storage aliasing, hidden views, and inplace updates."""

    def test_direct_fusion_value_reuse(self):
        """Producer-consumer chain should remain numerically stable."""
        r_off, r_on = compare_dvm_on_off("""
x = (torch.rand(128, dtype=torch.float32) + 0.1).npu()
y0 = torch.abs(x)
y1 = torch.sqrt(y0)
result = {
    "y0": y0.cpu(),
    "y1": y1.cpu(),
    "tail": (y1 * 2.0 + 1.0).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_external_sibling_views(self):
        """Two contiguous sibling views of one external tensor stay correct."""
        r_off, r_on = compare_dvm_on_off("""
base = (torch.rand(128, dtype=torch.float32) + 0.1).npu()
left = base[:64]
right = base[64:]
left_out = torch.sqrt(left)
right_out = torch.reciprocal(right)
result = {
    "left": left_out.cpu(),
    "right": right_out.cpu(),
    "sum": (left_out + right_out).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_view_of_fusion_value_read(self):
        """A hidden view of a fusion value should flush before the next read op."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(96, dtype=torch.float32).npu()
base = torch.abs(x)
view = base[16:80]
out = torch.sqrt(view)
result = {
    "view": view.cpu(),
    "out": out.cpu(),
    "tail": (out * 2.0 + 1.0).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_slice_broadcast_of_fusion_value_read(self):
        """A sliced fusion value reused by a broadcast add should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x0 = torch.linspace(-400, 399, steps=800, dtype=torch.float16).reshape(4, 200).npu()
y0 = torch.abs(x0)
y1 = y0[0, :]
y2 = torch.add(y0, y1)
result = {
    "y0": y0.cpu(),
    "y1": y1.cpu(),
    "y2": y2.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_dtype_reinterpret_of_fusion_value_read(self):
        """A dtype reinterpret view of a fusion value should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.linspace(-8, 7, steps=16, dtype=torch.float32).reshape(4, 4).npu()
other = torch.arange(16, dtype=torch.int32).reshape(4, 4).npu()
base = torch.abs(x)
view = base.view(torch.int32)
out = torch.add(view, other)
result = {
    "base": base.cpu(),
    "view": view.cpu(),
    "out": out.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_reshape_of_fusion_value_read(self):
        """A reshape-only view of a fusion value should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(8, 12, dtype=torch.float32).npu()
base = torch.abs(x)
view = base.reshape(4, 24)
out = torch.sqrt(view)
result = {
    "view": view.cpu(),
    "out": out.cpu(),
    "tail": (out + 1.0).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_transpose_of_fusion_value_read(self):
        """A transpose view of a fusion value should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(8, 12, dtype=torch.float32).npu()
base = torch.abs(x)
view = base.transpose(0, 1)
out = torch.relu(view)
result = {
    "view": view.cpu(),
    "out": out.cpu(),
    "tail": (out + 1.0).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_as_strided_of_fusion_value_read(self):
        """An as_strided view of a fusion value should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(16, 16, dtype=torch.float32).npu()
base = torch.abs(x)
view = torch.as_strided(base, (8, 8), (16, 1), 4)
out = torch.sqrt(view)
result = {
    "view": view.cpu(),
    "out": out.cpu(),
    "tail": (out + 1.0).cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_as_strided_inplace_metadata_change(self):
        """A contiguous-layout as_strided_ metadata change after a fusion value should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(16, dtype=torch.float32).npu()
base = torch.abs(x)
base.as_strided_((3, 4), (4, 1), 1)
out = torch.sqrt(base)
result = {
    "base": base.cpu(),
    "out": out.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_as_strided_inplace_metadata_change_noncontiguous(self):
        """A non-contiguous as_strided_ metadata change should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 4, dtype=torch.float32).npu()
rhs = torch.randn(4, 4, dtype=torch.float32).npu()
base = torch.abs(x)
base.as_strided_((4, 4), (1, 4), 0)
out = torch.mm(base, rhs)
result = {
    "base": base.cpu(),
    "out": out.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_set_metadata_change(self):
        """A set_ metadata change after a fusion value should stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(16, dtype=torch.float32).npu()
base = torch.abs(x)
base.set_(base.storage(), 1, (3, 4), (4, 1))
out = torch.sqrt(base)
result = {
    "base": base.cpu(),
    "out": out.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_view_of_fusion_value_write(self):
        """A writable view of a fusion value should flush before the inplace write."""
        r_off, r_on = compare_dvm_on_off("""
x0 = torch.randn(96, dtype=torch.float32)
x1 = torch.randn(96, dtype=torch.float32)
update = torch.randn(64, dtype=torch.float32)

base = x0.npu() * x1.npu()
view = base[16:80]
view.add_(update.npu())
result = {
    "base": base.cpu(),
    "view": view.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_hidden_view_then_inplace_base(self):
        """Creating a hidden view must not break a later inplace update on the base tensor."""
        r_off, r_on = compare_dvm_on_off("""
x0 = torch.randn(96, dtype=torch.float32)
x1 = torch.randn(96, dtype=torch.float32)
update = torch.randn(96, dtype=torch.float32)

base = x0.npu() * x1.npu()
alias = base[16:80]
base.add_(update.npu())
result = {
    "base": base.cpu(),
    "alias": alias.cpu(),
}
""")
        self._assert_match(r_off, r_on)

    def test_exact_inplace_on_fusion_output(self):
        """Exact inplace chains on one tensor stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(128, dtype=torch.float32).npu()
y = torch.randn(128, dtype=torch.float32).npu()
z = torch.randn(128, dtype=torch.float32).npu()

out = x * y
out.add_(z)
out.relu_()
result = out.cpu()
""")
        self._assert_match(r_off, r_on)

    def test_batch_norm_elemt_shape_switch(self):
        """One tensor reused with different logical DVM shapes must stay correct."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(2, 8, 4, 4, dtype=torch.float32)
mean = torch.randn(8, dtype=torch.float32)
invstd = torch.rand(8, dtype=torch.float32) + 0.1
weight = torch.randn(8, dtype=torch.float32)
bias = torch.randn(8, dtype=torch.float32)
other = torch.randn(8, dtype=torch.float32)

x_npu = x.npu()
mean_npu = mean.npu()
other_npu = other.npu()
bn = torch.batch_norm_elemt(x_npu, weight.npu(), bias.npu(), mean_npu, invstd.npu(), 1e-5)
add = torch.add(mean_npu, other_npu)
sub = torch.sub(mean_npu, other_npu)
result = {
    "bn": bn.cpu(),
    "add": add.cpu(),
    "sub": sub.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=5e-7)


# =============================================================================
# Deterministic reduce fusion patterns
# =============================================================================

class TestDvmDeterministicReduceFusionScenarios(_DvmTestBase):
    """Deterministic sum-heavy fusion patterns that should not depend on Python temporaries."""

    def test_multi_sum_chain_without_materialized_temporaries(self):
        """Keep non-return intermediates as temporary expressions to match network-side lazy fusion shape."""
        r_off, r_on = compare_dvm_on_off("""
torch.use_deterministic_algorithms(True)
p0 = torch.randn(512, 3072, dtype=torch.float32).npu()
p1 = torch.randn(4, 128, 768, dtype=torch.float32).npu()
p2 = torch.randn(4, 128, 768, dtype=torch.float32).npu()
p3 = torch.from_numpy(np.random.uniform(0.1, 1.0, size=(4, 128, 1)).astype(np.float32)).npu()
p4 = torch.randn(768, dtype=torch.float32).npu()
p5 = torch.randn(4, 128, 768, dtype=torch.float32).npu()

sum0 = torch.sum(p0, [0], True)
sum1 = torch.sum(p1, [0, 1], True)
sum2 = torch.sum(torch.neg(p1) * torch.div(torch.div(p2, p3), p3), [2], True)
mul0 = torch.div(p1, p3) * p4
sum3 = torch.sum(torch.div(p1, p3) * p5, [0, 1], True)
sum4 = torch.sum(torch.neg(torch.div(p1, p3) * p4), [2], True)

result = {
    "sum0": sum0.cpu(),
    "sum1": sum1.cpu(),
    "sum2": sum2.cpu(),
    "mul0": mul0.cpu(),
    "sum3": sum3.cpu(),
    "sum4": sum4.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-4)


# =============================================================================
# Fusion patterns
# =============================================================================

class TestDvmFusionPatterns(_DvmTestBase):
    """Complex fusion patterns: chains, RMSNorm, SwiGLU, attention, etc."""

    def test_fusion_chain(self):
        """relu((x + y) * 2.0 - 1.0)"""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128).npu()
y = torch.randn(4, 128).npu()
result = torch.relu(((x + y) * 2.0) - 1.0).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_gelu_fwd_bwd(self):
        """Gelu forward + backward fusion."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(4, 128)
x_npu = x.clone().npu().requires_grad_(True)
out = torch.nn.functional.gelu(x_npu, approximate="tanh")
out.sum().backward()
result = {"out": out.detach().cpu(), "grad": x_npu.grad.cpu()}
""")
        # gelu tanh approximation may differ by ~1 ULP between DVM and non-DVM kernels
        self._assert_match(r_off, r_on, atol=5e-7)

    def test_fusion_with_matmul(self):
        """MatMul flushes graph, post-matmul ops start new graph."""
        r_off, r_on = compare_dvm_on_off("""
x = torch.randn(32, 64, dtype=torch.float16).npu()
w = torch.randn(64, 32, dtype=torch.float16).npu()
bias = torch.randn(32, dtype=torch.float16).npu()
result = torch.relu(torch.mm(x, w) + bias).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_workspace_reuse_inplace_add_after_transposed_matmul(self):
        """Repeated inplace add fed by a transposed matmul should remain stable."""
        r_off, r_on = compare_dvm_on_off("""
x0 = torch.from_numpy(np.random.normal(0, 0.01, (512, 1024)).astype(np.float16)).npu()
x1 = torch.from_numpy(np.random.normal(0, 0.01, (512, 448)).astype(np.float16)).npu()
x2 = torch.from_numpy(np.random.normal(0, 0.01, (1024, 448)).astype(np.float16)).npu()

outputs = []
for _ in range(4):
    y0 = x2.add_(torch.mm(x0.transpose(0, 1), x1))
    outputs.append(y0.cpu())

result = outputs
""")
        self._assert_match(r_off, r_on, atol=1e-3)

    def test_rmsnorm(self):
        """LLaMA-style RMSNorm."""
        r_off, r_on = compare_dvm_on_off("""
B, S, H = 2, 128, 256
x = torch.randn(B, S, H).npu()
w = torch.randn(H).npu()
eps = 1e-6
var = x.pow(2).mean(-1, keepdim=True)
result = (x / torch.sqrt(var + eps) * w).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_swiglu(self):
        """SwiGLU: silu(x @ W_gate) * (x @ W_up)"""
        r_off, r_on = compare_dvm_on_off("""
B, S, H, FFN = 2, 64, 128, 256
x = torch.randn(B, S, H, dtype=torch.float16).npu()
w_gate = torch.randn(H, FFN, dtype=torch.float16).npu()
w_up = torch.randn(H, FFN, dtype=torch.float16).npu()
result = (torch.nn.functional.silu(x @ w_gate) * (x @ w_up)).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_attention_score(self):
        """Manual softmax(Q@K^T / sqrt(d))"""
        r_off, r_on = compare_dvm_on_off("""
import math
B, H, S, D = 1, 4, 32, 64
Q = torch.randn(B, H, S, D, dtype=torch.float16).npu()
K = torch.randn(B, H, S, D, dtype=torch.float16).npu()
scale = 1.0 / math.sqrt(D)
scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
max_s = scores.max(dim=-1, keepdim=True).values
exp_s = torch.exp(scores - max_s)
result = (exp_s / exp_s.sum(dim=-1, keepdim=True)).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_residual_layernorm(self):
        """h = x + res; layernorm(h)"""
        r_off, r_on = compare_dvm_on_off("""
B, S, H = 2, 64, 256
x = torch.randn(B, S, H).npu()
res = torch.randn(B, S, H).npu()
gamma = torch.randn(H).npu()
beta = torch.randn(H).npu()
h = x + res
mean = h.mean(-1, keepdim=True)
var = ((h - mean) ** 2).mean(-1, keepdim=True)
result = ((h - mean) / torch.sqrt(var + 1e-5) * gamma + beta).cpu()
""")
        self._assert_match(r_off, r_on)

    def test_adam_step(self):
        """Simulates one Adam step with foreach ops."""
        r_off, r_on = compare_dvm_on_off("""
N = 6
params = [torch.randn(128, 128).npu() for _ in range(N)]
grads = [torch.randn(128, 128).npu() for _ in range(N)]
m = [torch.zeros(128, 128).npu() for _ in range(N)]
v = [torch.zeros(128, 128).npu() for _ in range(N)]
beta1, beta2, lr, eps, step = 0.9, 0.999, 1e-3, 1e-8, 5

torch._foreach_mul_(m, beta1)
torch._foreach_add_(m, grads, alpha=1 - beta1)
torch._foreach_mul_(v, beta2)
torch._foreach_addcmul_(v, grads, grads, value=1 - beta2)
bc1, bc2 = 1 - beta1 ** step, 1 - beta2 ** step
m_hat = [mi / bc1 for mi in m]
v_hat = [vi / bc2 for vi in v]
v_sqrt = torch._foreach_sqrt(v_hat)
torch._foreach_add_(v_sqrt, eps)
torch._foreach_addcdiv_(params, m_hat, v_sqrt, value=-lr)
result = [p.cpu() for p in params]
""")
        self._assert_match(r_off, r_on)

    def test_long_chain_20ops(self):
        """20-op chain: no precision drift vs non-DVM."""
        r_off, r_on = compare_dvm_on_off("""
x = (torch.randn(64, 64) * 0.1).npu()
for _ in range(5):
    x = x * 1.01 + 0.001
    x = torch.relu(x)
    x = x - 0.0005
    x = torch.sigmoid(x)
result = x.cpu()
""")
        self._assert_match(r_off, r_on)

    def test_independent_chains(self):
        """Two unrelated chains on same stream."""
        r_off, r_on = compare_dvm_on_off("""
a = torch.randn(32, 32).npu()
b = torch.randn(32, 32).npu()
c = torch.relu(a + 1.0) * 2.0
d = torch.sigmoid(b - 0.5) + 1.0
result = {"c": c.cpu(), "d": d.cpu()}
""")
        self._assert_match(r_off, r_on)


# =============================================================================
# Small networks forward + backward
# =============================================================================

class TestDvmSmallNetworks(_DvmTestBase):
    """Small networks with forward + backward, comparing DVM on vs off.

    Note: backward passes through deep matmul chains may have tiny numerical
    differences because DVM fusion can change floating-point operation ordering
    (e.g., intermediate values kept in registers vs materialized to memory).
    This is NOT a DVM bug -- the same phenomenon occurs with different CUDA
    kernel implementations or different reduction orderings. We use small
    tolerances for backward-pass gradients accordingly.
    """

    def test_mlp_2layer_fwd_bwd(self):
        """2-layer MLP: Linear -> ReLU -> Linear -> loss -> backward."""
        r_off, r_on = compare_dvm_on_off("""
H, FFN = 64, 128
w1 = torch.randn(H, FFN)
b1 = torch.randn(FFN)
w2 = torch.randn(FFN, H)
b2 = torch.randn(H)
x = torch.randn(8, H)
target = torch.randn(8, H)

w1_npu = w1.clone().npu().requires_grad_(True)
b1_npu = b1.clone().npu().requires_grad_(True)
w2_npu = w2.clone().npu().requires_grad_(True)
b2_npu = b2.clone().npu().requires_grad_(True)
x_npu = x.npu()
target_npu = target.npu()

h = torch.relu(x_npu @ w1_npu + b1_npu)
out = h @ w2_npu + b2_npu
loss = ((out - target_npu) ** 2).mean()
loss.backward()

result = {
    "output": out.detach().cpu(),
    "loss": loss.detach().cpu(),
    "w1_grad": w1_npu.grad.cpu(),
    "b1_grad": b1_npu.grad.cpu(),
    "w2_grad": w2_npu.grad.cpu(),
    "b2_grad": b2_npu.grad.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-5)

    def test_mlp_3layer_silu(self):
        """3-layer MLP: Linear -> SiLU -> Linear -> SiLU -> Linear."""
        r_off, r_on = compare_dvm_on_off("""
D = 64
w1 = torch.randn(D, D * 2)
w2 = torch.randn(D * 2, D)
w3 = torch.randn(D, D)
x = torch.randn(4, D)

w1n = w1.clone().npu().requires_grad_(True)
w2n = w2.clone().npu().requires_grad_(True)
w3n = w3.clone().npu().requires_grad_(True)
xn = x.npu()

h1 = torch.nn.functional.silu(xn @ w1n)
h2 = torch.nn.functional.silu(h1 @ w2n)
out = h2 @ w3n
loss = out.sum()
loss.backward()

result = {
    "output": out.detach().cpu(),
    "w1_grad": w1n.grad.cpu(),
    "w2_grad": w2n.grad.cpu(),
    "w3_grad": w3n.grad.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=1e-3)

    def test_transformer_ffn_fwd_bwd(self):
        """FFN: x + gelu(x @ W1 + b1) @ W2 + b2, with backward (fp16)."""
        r_off, r_on = compare_dvm_on_off("""
B, S, H, FFN = 2, 16, 64, 128
x = torch.randn(B, S, H, dtype=torch.float16)
w1 = torch.randn(H, FFN, dtype=torch.float16)
b1 = torch.randn(FFN, dtype=torch.float16)
w2 = torch.randn(FFN, H, dtype=torch.float16)
b2 = torch.randn(H, dtype=torch.float16)

xn = x.clone().npu().requires_grad_(True)
w1n = w1.clone().npu().requires_grad_(True)
b1n = b1.clone().npu().requires_grad_(True)
w2n = w2.clone().npu().requires_grad_(True)
b2n = b2.clone().npu().requires_grad_(True)

h = torch.nn.functional.gelu(xn @ w1n + b1n, approximate="tanh")
out = xn + h @ w2n + b2n
loss = out.float().sum()
loss.backward()

result = {
    "output": out.detach().cpu(),
    "x_grad": xn.grad.cpu(),
    "w1_grad": w1n.grad.cpu(),
    "w2_grad": w2n.grad.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=0.02)

    def test_training_loop_3steps(self):
        """3-step training loop with SGD-like update."""
        r_off, r_on = compare_dvm_on_off("""
H = 32
w = torch.randn(H, H)
x = torch.randn(8, H)
target = torch.randn(8, H)
lr = 0.01

wn = w.clone().npu().requires_grad_(True)
xn = x.npu()
tn = target.npu()

losses = []
for step in range(3):
    out = torch.relu(xn @ wn)
    loss = ((out - tn) ** 2).mean()
    loss.backward()
    losses.append(loss.detach().cpu().item())
    with torch.no_grad():
        wn -= lr * wn.grad
        wn.grad.zero_()

result = {
    "losses": losses,
    "final_w": wn.detach().cpu(),
}
""")
        import torch
        for i, (a, b) in enumerate(zip(r_off["losses"], r_on["losses"])):
            self.assertAlmostEqual(a, b, places=4, msg=f"loss step {i}")
        diff = (r_off["final_w"].float() - r_on["final_w"].float()).abs().max().item()
        self.assertLessEqual(diff, 1e-5, f"final_w max_diff={diff:.2e}")

    def test_swiglu_residual_fwd_bwd(self):
        """LLaMA-style: x + SwiGLU(RMSNorm(x))"""
        r_off, r_on = compare_dvm_on_off("""
B, S, H, FFN = 1, 32, 64, 128
x = torch.randn(B, S, H)
w_gate = torch.randn(H, FFN)
w_up = torch.randn(H, FFN)
w_down = torch.randn(FFN, H)
rms_w = torch.randn(H)
eps = 1e-6

xn = x.clone().npu().requires_grad_(True)
wg = w_gate.clone().npu().requires_grad_(True)
wu = w_up.clone().npu().requires_grad_(True)
wd = w_down.clone().npu().requires_grad_(True)
rw = rms_w.clone().npu().requires_grad_(True)

# RMSNorm
var = xn.pow(2).mean(-1, keepdim=True)
h = xn / torch.sqrt(var + eps) * rw
# SwiGLU
gate = torch.nn.functional.silu(h @ wg)
up = h @ wu
ffn_out = (gate * up) @ wd
# Residual
out = xn + ffn_out
loss = out.sum()
loss.backward()

result = {
    "output": out.detach().cpu(),
    "x_grad": xn.grad.cpu(),
    "wg_grad": wg.grad.cpu(),
    "wu_grad": wu.grad.cpu(),
    "wd_grad": wd.grad.cpu(),
    "rw_grad": rw.grad.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=5e-3)

    def test_multihead_attention_fwd_bwd(self):
        """Simplified multi-head attention forward + backward (fp16)."""
        r_off, r_on = compare_dvm_on_off("""
import math
B, H, S, D = 1, 2, 16, 32
Wq = torch.randn(H * D, H * D, dtype=torch.float16)
Wk = torch.randn(H * D, H * D, dtype=torch.float16)
Wv = torch.randn(H * D, H * D, dtype=torch.float16)
Wo = torch.randn(H * D, H * D, dtype=torch.float16)
x = torch.randn(B, S, H * D, dtype=torch.float16)

xn = x.clone().npu().requires_grad_(True)
wq = Wq.clone().npu().requires_grad_(True)
wk = Wk.clone().npu().requires_grad_(True)
wv = Wv.clone().npu().requires_grad_(True)
wo = Wo.clone().npu().requires_grad_(True)

Q = (xn @ wq).view(B, S, H, D).transpose(1, 2)
K = (xn @ wk).view(B, S, H, D).transpose(1, 2)
V = (xn @ wv).view(B, S, H, D).transpose(1, 2)

scale = 1.0 / math.sqrt(D)
scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
max_s = scores.max(dim=-1, keepdim=True).values
exp_s = torch.exp(scores - max_s)
attn = exp_s / exp_s.sum(dim=-1, keepdim=True)
out = torch.matmul(attn, V)
out = out.transpose(1, 2).contiguous().view(B, S, H * D)
out = out @ wo

loss = out.float().sum()
loss.backward()

result = {
    "output": out.detach().cpu(),
    "x_grad": xn.grad.cpu(),
    "wq_grad": wq.grad.cpu(),
    "wo_grad": wo.grad.cpu(),
}
""")
        self._assert_match(r_off, r_on, atol=0.02)


# =============================================================================
# Guarded fallbacks
# =============================================================================

class TestDvmGuardedFallbacks(_DvmTestBase):
    """Cases that should cleanly fall back instead of entering the DVM path."""

    def test_sum_out_with_cpu_output(self):
        """A CPU out tensor should raise the same clean error with DVM off and on."""
        r_off, r_on = compare_dvm_on_off_error("""
x = torch.randn(4, 16, dtype=torch.float32).npu()
out = torch.full((4,), -999.0, dtype=torch.float32)
torch.sum(x, dim=1, out=out)
""")
        self.assertNotEqual(r_off.returncode, 0)
        self.assertEqual(r_off.returncode, r_on.returncode)
        self.assertIn("output with device cpu doesn't match the desired device NPU", r_off.stderr)
        self.assertIn("output with device cpu doesn't match the desired device NPU", r_on.stderr)


# =============================================================================
# Op-level flag tests
# =============================================================================

class TestDvmFlags(_DvmTestBase):
    """Test op-level disable/enable flags."""

    def _run_with_flags(self, flags, code):
        """Run code with specific DVM flags."""
        import torch
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "result.pt")
            env = os.environ.copy()
            env.pop("TORCH_NPU_LAZY_FUSION", None)
            env["TORCH_NPU_LAZY_FUSION"] = flags
            full_code = f"""
import torch, torch_npu
import numpy as np
torch.manual_seed(42)
np.random.seed(1)
{code}
torch.save(result, "{save_path}")
"""
            r = subprocess.run(
                [sys.executable, "-c", full_code],
                env=env, capture_output=True, text=True, timeout=120
            )
            if r.returncode != 0:
                self.fail(f"Subprocess (flags={flags}) failed:\n{r.stderr[-500:]}")
            return torch.load(save_path, weights_only=False)

    def test_disable_specific_op(self):
        """disable_ops=add should still produce correct results."""
        code = """
x = torch.randn(4, 4).npu()
y = torch.randn(4, 4).npu()
result = (x + y).cpu()
"""
        r_off, _ = compare_dvm_on_off(code)
        r_flag = self._run_with_flags("True disable_ops=add", code)
        self._assert_match(r_off, r_flag)

    def test_enable_ops_only(self):
        """enable_ops_only=mul should still produce correct results."""
        code = """
x = torch.randn(4, 4).npu()
result = (x * 2.0).cpu()
"""
        r_off, _ = compare_dvm_on_off(code)
        r_flag = self._run_with_flags("True enable_ops_only=mul", code)
        self._assert_match(r_off, r_flag)


# =============================================================================
# BatchNorm
# =============================================================================

class TestDvmBatchNorm(_DvmTestBase):
    """BatchNorm ops: native_batch_norm, native_batch_norm_backward, stats, gather_stats_with_counts, elemt, backward_elemt."""

    def test_native_batch_norm_inference(self):
        shapes = [(4, 32), (2, 32, 4, 8)]
        configs = [(True, True), (False, False)]
        for shape in shapes:
            for with_weight, with_bias in configs:
                with self.subTest(shape=shape, with_weight=with_weight, with_bias=with_bias):
                    r_off, r_on = compare_dvm_on_off(f"""
shape = {shape}
with_weight = {with_weight}
with_bias = {with_bias}
c = shape[1]

x_np = np.random.normal(0, 1, shape).astype(np.float32)
weight_np = np.random.normal(0, 1, (c,)).astype(np.float32) if with_weight else None
bias_np = np.random.normal(0, 1, (c,)).astype(np.float32) if with_bias else None
running_mean_np = np.random.normal(0, 1, (c,)).astype(np.float32)
running_var_np = np.abs(np.random.normal(0, 1, (c,)).astype(np.float32)) + 1e-3

x = torch.from_numpy(x_np).npu()
weight = None if weight_np is None else torch.from_numpy(weight_np).npu()
bias = None if bias_np is None else torch.from_numpy(bias_np).npu()
running_mean = torch.from_numpy(running_mean_np).npu()
running_var = torch.from_numpy(running_var_np).npu()

batch_norm_out = torch.batch_norm(
    x,
    weight,
    bias,
    running_mean,
    running_var,
    False,
    0.1,
    1e-5,
    False,
)
native_out, save_mean, save_invstd = torch.ops.aten.native_batch_norm.default(
    x,
    weight,
    bias,
    running_mean,
    running_var,
    False,
    0.1,
    1e-5,
)

result = {{
    "batch_norm": batch_norm_out.cpu(),
    "batch_norm_relu": torch.relu(batch_norm_out).cpu(),
    "native_out": native_out.cpu(),
    "save_mean": save_mean.cpu(),
    "save_invstd": save_invstd.cpu(),
}}
""")
                    self._assert_match(
                        r_off, r_on, atol=1e-4,
                        msg=f" shape={shape} with_weight={with_weight} with_bias={with_bias}"
                    )

    def test_native_batch_norm_backward_inference(self):
        shapes = [(4, 32), (2, 32, 4, 8)]
        output_masks = [
            [True, True, True],
            [True, False, False],
            [False, True, False],
            [False, False, True],
            [True, True, False],
            [True, False, True],
            [False, True, True],
        ]
        for output_mask in output_masks:
            for shape in shapes:
                with self.subTest(shape=shape, output_mask=output_mask):
                    r_off, r_on = compare_dvm_on_off(f"""
shape = {shape}
output_mask = {output_mask}
c = shape[1]

x_np = np.random.normal(0, 1, shape).astype(np.float32)
dy_np = np.random.normal(0, 1, shape).astype(np.float32)
weight_np = np.random.normal(0, 1, (c,)).astype(np.float32)
running_mean_np = np.random.normal(0, 1, (c,)).astype(np.float32)
running_var_np = np.abs(np.random.normal(0, 1, (c,)).astype(np.float32)) + 1e-3
save_mean_np = np.random.normal(0, 1, (c,)).astype(np.float32)
save_invstd_np = np.abs(np.random.normal(0, 1, (c,)).astype(np.float32)) + 1e-3

x = torch.from_numpy(x_np).npu()
dy = torch.from_numpy(dy_np).npu()
weight = torch.from_numpy(weight_np).npu()
running_mean = torch.from_numpy(running_mean_np).npu()
running_var = torch.from_numpy(running_var_np).npu()
save_mean = torch.from_numpy(save_mean_np).npu()
save_invstd = torch.from_numpy(save_invstd_np).npu()

grad_input, grad_weight, grad_bias = torch.ops.aten.native_batch_norm_backward.default(
    dy,
    x,
    weight,
    running_mean,
    running_var,
    save_mean,
    save_invstd,
    False,
    1e-5,
    output_mask,
)

result = {{}}
if output_mask[0]:
    result["grad_input"] = grad_input.cpu()
if output_mask[1]:
    result["grad_weight"] = grad_weight.cpu()
if output_mask[2]:
    result["grad_bias"] = grad_bias.cpu()
""")
                    self._assert_match(
                        r_off, r_on, atol=1e-4,
                        msg=f" shape={shape} output_mask={output_mask}"
                    )

    def test_batch_norm_stats(self):
        shapes = [(1, 32, 2, 4)]
        for shape in shapes:
            with self.subTest(shape=shape):
                r_off, r_on = compare_dvm_on_off(f"""
shape = {shape}
x = torch.randn(shape, dtype=torch.float32)
m, i = torch.batch_norm_stats(x.npu(), 1e-5)

result = {{
    "bn_stats_mean": m.cpu(),
    "bn_stats_invstd": i.cpu(),
}}
""")
                # batch_norm internal reduction order may differ by ~1 ULP
                self._assert_match(r_off, r_on, atol=5e-7, msg=f" shape={shape}")

    def test_batch_norm_gather_stats_with_counts(self):
        shapes = [(1, 32, 2, 4)]
        for shape in shapes:
            for with_running in (True, False):
                with self.subTest(shape=shape, with_running=with_running):
                    r_off, r_on = compare_dvm_on_off(f"""
shape = {shape}
with_running = {with_running}
rank = 4
n, c, h, w = shape

x_np = np.random.normal(0, 1, shape).astype(np.float32)
mean_np = np.random.normal(0, 1, (rank, c)).astype(np.float32)
invstd_np = np.abs(np.random.normal(0, 1, (rank, c)).astype(np.float32)) + 1e-5
counts_np = np.array([[(n + i) * h * w] for i in range(rank)], dtype=np.float32)
global_stats_np = np.concatenate((mean_np, invstd_np, counts_np), axis=-1)

running_mean_np = np.random.normal(0, 1, (c,)).astype(np.float32) if with_running else None
running_var_np = np.random.normal(0, 1, (c,)).astype(np.float32) if with_running else None

x = torch.from_numpy(x_np).npu()
global_stats = torch.from_numpy(global_stats_np).npu()
mean_all, invstd_all, count_all = torch.split(global_stats, c, dim=1)
running_mean_npu = None if running_mean_np is None else torch.from_numpy(running_mean_np).npu()
running_var_npu = None if running_var_np is None else torch.from_numpy(running_var_np).npu()

out_mean, out_invstd = torch.batch_norm_gather_stats_with_counts(
    x,
    mean_all,
    invstd_all,
    running_mean_npu,
    running_var_npu,
    0.1,
    1e-5,
    count_all.view(-1),
)

result = {{
    "mean": out_mean.cpu(),
    "invstd": out_invstd.cpu(),
}}
if with_running:
    result["running_mean"] = running_mean_npu.cpu()
    result["running_var"] = running_var_npu.cpu()
""")
                    self._assert_match(r_off, r_on, atol=1e-4, msg=f" shape={shape} with_running={with_running}")

    def test_batch_norm_elemt(self):
        shapes = [(1, 32, 2, 4)]
        configs = [(True, True), (False, True), (True, False), (False, False)]
        for shape in shapes:
            for with_weight, with_bias in configs:
                with self.subTest(shape=shape, with_weight=with_weight, with_bias=with_bias):
                    r_off, r_on = compare_dvm_on_off(f"""
shape = {shape}
with_weight = {with_weight}
with_bias = {with_bias}
c = shape[1]

x_np = np.random.normal(0, 1, shape).astype(np.float32)
mean_np = np.random.normal(0, 1, (c,)).astype(np.float32)
invstd_np = np.abs(np.random.normal(0, 1, (c,)).astype(np.float32)) + 1e-5
weight_np = np.random.normal(0, 1, (c,)).astype(np.float32) if with_weight else None
bias_np = np.random.normal(0, 1, (c,)).astype(np.float32) if with_bias else None

x = torch.from_numpy(x_np).npu()
mean = torch.from_numpy(mean_np).npu()
invstd = torch.from_numpy(invstd_np).npu()
weight = None if weight_np is None else torch.from_numpy(weight_np).npu()
bias = None if bias_np is None else torch.from_numpy(bias_np).npu()

out = torch.batch_norm_elemt(
    x,
    weight,
    bias,
    mean,
    invstd,
    1e-5,
)

result = out.cpu()
""")
                    self._assert_match(
                        r_off, r_on, atol=1e-4,
                        msg=f" shape={shape} with_weight={with_weight} with_bias={with_bias}"
                    )

    def test_batch_norm_backward_elemt(self):
        shapes = [(1, 32, 2, 4)]
        for shape in shapes:
            with self.subTest(shape=shape):
                r_off, r_on = compare_dvm_on_off(f"""
shape = {shape}
rank = 4
n, c, h, w = shape

dout_np = np.random.normal(0, 1, shape).astype(np.float32)
x_np = np.random.normal(0, 1, shape).astype(np.float32)
mean_np = np.random.normal(0, 1, (c,)).astype(np.float32)
invstd_np = np.abs(np.random.normal(0, 1, (c,)).astype(np.float32)) + 1e-5
weight_np = np.random.normal(0, 1, (c,)).astype(np.float32)
sum_dy_np = np.random.normal(0, 1, (c,)).astype(np.float32)
sum_dy_xmu_np = np.random.normal(0, 1, (c,)).astype(np.float32)
count_np = np.array([[(n + i) * h * w] for i in range(rank)], dtype=np.float32)

dout = torch.from_numpy(dout_np).npu()
x = torch.from_numpy(x_np).npu()
mean = torch.from_numpy(mean_np).npu()
invstd = torch.from_numpy(invstd_np).npu()
weight = torch.from_numpy(weight_np).npu()
sum_dy = torch.from_numpy(sum_dy_np).npu()
sum_dy_xmu = torch.from_numpy(sum_dy_xmu_np).npu()
count = torch.from_numpy(count_np).npu()

out = torch.batch_norm_backward_elemt(
    dout,
    x,
    mean,
    invstd,
    weight,
    sum_dy,
    sum_dy_xmu,
    count,
)

result = out.cpu()
""")
                self._assert_match(r_off, r_on, atol=1e-4, msg=f" shape={shape}")

    def test_batch_norm_backward_elemt_without_weight(self):
        shapes = [(1, 32, 2, 4)]
        for shape in shapes:
            with self.subTest(shape=shape):
                r_off, r_on = compare_dvm_on_off(f"""
shape = {shape}
rank = 4
n, c, h, w = shape

dout_np = np.random.normal(0, 1, shape).astype(np.float32)
x_np = np.random.normal(0, 1, shape).astype(np.float32)
mean_np = np.random.normal(0, 1, (c,)).astype(np.float32)
invstd_np = np.abs(np.random.normal(0, 1, (c,)).astype(np.float32)) + 1e-5
sum_dy_np = np.random.normal(0, 1, (c,)).astype(np.float32)
sum_dy_xmu_np = np.random.normal(0, 1, (c,)).astype(np.float32)
count_np = np.array([[(n + i) * h * w] for i in range(rank)], dtype=np.float32)

dout = torch.from_numpy(dout_np).npu()
x = torch.from_numpy(x_np).npu()
mean = torch.from_numpy(mean_np).npu()
invstd = torch.from_numpy(invstd_np).npu()
sum_dy = torch.from_numpy(sum_dy_np).npu()
sum_dy_xmu = torch.from_numpy(sum_dy_xmu_np).npu()
count = torch.from_numpy(count_np).npu()

out = torch.batch_norm_backward_elemt(
    dout,
    x,
    mean,
    invstd,
    None,
    sum_dy,
    sum_dy_xmu,
    count,
)

result = out.cpu()
""")
                self._assert_match(r_off, r_on, atol=1e-4, msg=f" shape={shape}")


if __name__ == "__main__":
    unittest.main()

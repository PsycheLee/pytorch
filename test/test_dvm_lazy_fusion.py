"""Tests for DVM (Device Virtual Machine) lazy fusion.

DVM lazy fusion is enabled via environment variable before process start:
    ASCEND_LAZY_FUSION_FLAGS="--opt_level=2" python test_dvm_lazy_fusion.py

LazyFusionFlags is parsed once at process startup from ASCEND_LAZY_FUSION_FLAGS,
so the env var MUST be set before importing torch_npu.
"""

import os
import sys
import unittest
import subprocess

# Set DVM flags before importing torch_npu (flags are parsed at static init time)
if "ASCEND_LAZY_FUSION_FLAGS" not in os.environ:
    os.environ["ASCEND_LAZY_FUSION_FLAGS"] = "--opt_level=2"

import torch
import torch_npu
import torch_npu.testing


class TestDvmLazyFusion(unittest.TestCase):
    """Test DVM lazy fusion correctness by comparing NPU results against CPU."""

    SHAPE = (4, 128)
    ATOL_FP16 = 1e-3
    RTOL_FP16 = 1e-3
    ATOL_FP32 = 1e-5
    RTOL_FP32 = 1e-5
    ATOL_BF16 = 1e-2
    RTOL_BF16 = 1e-2

    def _get_tol(self, dtype):
        if dtype == torch.float16:
            return self.ATOL_FP16, self.RTOL_FP16
        elif dtype == torch.bfloat16:
            return self.ATOL_BF16, self.RTOL_BF16
        return self.ATOL_FP32, self.RTOL_FP32

    def _assert_close(self, npu_result, cpu_result, dtype=torch.float32):
        atol, rtol = self._get_tol(dtype)
        if isinstance(cpu_result, (tuple, list)):
            for n, c in zip(npu_result, cpu_result):
                torch.testing.assert_close(n.cpu(), c, atol=atol, rtol=rtol)
        else:
            torch.testing.assert_close(npu_result.cpu(), cpu_result, atol=atol, rtol=rtol)

    def _rand(self, shape=None, dtype=torch.float32, low=-1.0, high=1.0):
        if shape is None:
            shape = self.SHAPE
        return torch.randn(shape, dtype=dtype) * (high - low) + low

    def _rand_pos(self, shape=None, dtype=torch.float32):
        if shape is None:
            shape = self.SHAPE
        return torch.rand(shape, dtype=dtype) + 0.1

    # ===================== Unary =====================
    def test_abs(self):
        x = self._rand()
        expected = torch.abs(x)
        result = torch.abs(x.npu())
        self._assert_close(result, expected)

    def test_neg(self):
        x = self._rand()
        expected = torch.neg(x)
        result = torch.neg(x.npu())
        self._assert_close(result, expected)

    def test_sqrt(self):
        x = self._rand_pos()
        expected = torch.sqrt(x)
        result = torch.sqrt(x.npu())
        self._assert_close(result, expected)

    def test_exp(self):
        x = self._rand(low=-2.0, high=2.0)
        expected = torch.exp(x)
        result = torch.exp(x.npu())
        self._assert_close(result, expected)

    def test_exp_(self):
        x = self._rand(low=-2.0, high=2.0)
        expected = x.clone().exp_()
        x_npu = x.npu()
        x_npu.exp_()
        self._assert_close(x_npu, expected)

    def test_reciprocal(self):
        x = self._rand_pos()
        expected = torch.reciprocal(x)
        result = torch.reciprocal(x.npu())
        self._assert_close(result, expected)

    # ===================== Binary: add/sub/mul/div =====================
    def test_add(self):
        x, y = self._rand(), self._rand()
        expected = torch.add(x, y)
        result = torch.add(x.npu(), y.npu())
        self._assert_close(result, expected)

    def test_add_alpha(self):
        x, y = self._rand(), self._rand()
        expected = torch.add(x, y, alpha=2.5)
        result = torch.add(x.npu(), y.npu(), alpha=2.5)
        self._assert_close(result, expected)

    def test_add_(self):
        x, y = self._rand(), self._rand()
        expected = x.clone().add_(y)
        x_npu = x.npu()
        x_npu.add_(y.npu())
        self._assert_close(x_npu, expected)

    def test_sub(self):
        x, y = self._rand(), self._rand()
        expected = torch.sub(x, y)
        result = torch.sub(x.npu(), y.npu())
        self._assert_close(result, expected)

    def test_sub_(self):
        x, y = self._rand(), self._rand()
        expected = x.clone().sub_(y)
        x_npu = x.npu()
        x_npu.sub_(y.npu())
        self._assert_close(x_npu, expected)

    def test_mul_scalar(self):
        x = self._rand()
        expected = x * 3.14
        result = x.npu() * 3.14
        self._assert_close(result, expected)

    def test_mul_tensor(self):
        x, y = self._rand(), self._rand()
        expected = x * y
        result = x.npu() * y.npu()
        self._assert_close(result, expected)

    def test_mul_(self):
        x, y = self._rand(), self._rand()
        expected = x.clone().mul_(y)
        x_npu = x.npu()
        x_npu.mul_(y.npu())
        self._assert_close(x_npu, expected)

    def test_div_scalar(self):
        x = self._rand()
        expected = x / 2.0
        result = x.npu() / 2.0
        self._assert_close(result, expected)

    def test_div_tensor(self):
        x, y = self._rand(), self._rand_pos()
        expected = x / y
        result = x.npu() / y.npu()
        self._assert_close(result, expected)

    def test_div_(self):
        x, y = self._rand(), self._rand_pos()
        expected = x.clone().div_(y)
        x_npu = x.npu()
        x_npu.div_(y.npu())
        self._assert_close(x_npu, expected)

    # ===================== Comparison =====================
    def test_eq_scalar(self):
        x = self._rand()
        expected = torch.eq(x, 0.0)
        result = torch.eq(x.npu(), 0.0)
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_eq_tensor(self):
        x = self._rand()
        expected = torch.eq(x, x)
        result = torch.eq(x.npu(), x.npu())
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_ne(self):
        x, y = self._rand(), self._rand()
        expected = torch.ne(x, y)
        result = torch.ne(x.npu(), y.npu())
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_gt(self):
        x = self._rand()
        expected = torch.gt(x, 0.0)
        result = torch.gt(x.npu(), 0.0)
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_ge(self):
        x, y = self._rand(), self._rand()
        expected = torch.ge(x, y)
        result = torch.ge(x.npu(), y.npu())
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_lt(self):
        x = self._rand()
        expected = torch.lt(x, 0.0)
        result = torch.lt(x.npu(), 0.0)
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_le(self):
        x, y = self._rand(), self._rand()
        expected = torch.le(x, y)
        result = torch.le(x.npu(), y.npu())
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_maximum(self):
        x, y = self._rand(), self._rand()
        expected = torch.maximum(x, y)
        result = torch.maximum(x.npu(), y.npu())
        self._assert_close(result, expected)

    def test_minimum(self):
        x, y = self._rand(), self._rand()
        expected = torch.minimum(x, y)
        result = torch.minimum(x.npu(), y.npu())
        self._assert_close(result, expected)

    # ===================== Activation =====================
    def test_sigmoid(self):
        x = self._rand()
        expected = torch.sigmoid(x)
        result = torch.sigmoid(x.npu())
        self._assert_close(result, expected)

    def test_sigmoid_backward(self):
        x_cpu = self._rand().requires_grad_(True)
        x_npu = x_cpu.detach().clone().npu().requires_grad_(True)
        torch.sigmoid(x_cpu).sum().backward()
        torch.sigmoid(x_npu).sum().backward()
        self._assert_close(x_npu.grad, x_cpu.grad)

    def test_gelu(self):
        x = self._rand()
        expected = torch.nn.functional.gelu(x, approximate="tanh")
        result = torch.nn.functional.gelu(x.npu(), approximate="tanh")
        self._assert_close(result, expected)

    def test_gelu_backward(self):
        x_cpu = self._rand().requires_grad_(True)
        x_npu = x_cpu.detach().clone().npu().requires_grad_(True)
        torch.nn.functional.gelu(x_cpu, approximate="tanh").sum().backward()
        torch.nn.functional.gelu(x_npu, approximate="tanh").sum().backward()
        self._assert_close(x_npu.grad, x_cpu.grad)

    def test_relu(self):
        x = self._rand()
        expected = torch.relu(x)
        result = torch.relu(x.npu())
        self._assert_close(result, expected)

    def test_relu_(self):
        x = self._rand()
        expected = x.clone().relu_()
        x_npu = x.npu()
        x_npu.relu_()
        self._assert_close(x_npu, expected)

    def test_silu(self):
        x = self._rand()
        expected = torch.nn.functional.silu(x)
        result = torch.nn.functional.silu(x.npu())
        self._assert_close(result, expected)

    def test_silu_backward(self):
        x_cpu = self._rand().requires_grad_(True)
        x_npu = x_cpu.detach().clone().npu().requires_grad_(True)
        torch.nn.functional.silu(x_cpu).sum().backward()
        torch.nn.functional.silu(x_npu).sum().backward()
        self._assert_close(x_npu.grad, x_cpu.grad)

    # ===================== Reduce =====================
    def test_sum_all(self):
        x = self._rand()
        expected = torch.sum(x)
        result = torch.sum(x.npu())
        self._assert_close(result, expected)

    def test_sum_dim(self):
        x = self._rand()
        expected = torch.sum(x, dim=1, keepdim=True)
        result = torch.sum(x.npu(), dim=1, keepdim=True)
        self._assert_close(result, expected)

    def test_sum_multi_dim(self):
        x = self._rand(shape=(2, 4, 8))
        expected = torch.sum(x, dim=[0, 2])
        result = torch.sum(x.npu(), dim=[0, 2])
        self._assert_close(result, expected)

    # ===================== MatMul =====================
    def test_mm(self):
        x = self._rand(shape=(32, 64), dtype=torch.float16)
        y = self._rand(shape=(64, 48), dtype=torch.float16)
        expected = torch.mm(x.float(), y.float()).half()
        result = torch.mm(x.npu(), y.npu())
        self._assert_close(result, expected, dtype=torch.float16)

    def test_bmm(self):
        x = self._rand(shape=(2, 32, 64), dtype=torch.float16)
        y = self._rand(shape=(2, 64, 48), dtype=torch.float16)
        expected = torch.bmm(x.float(), y.float()).half()
        result = torch.bmm(x.npu(), y.npu())
        self._assert_close(result, expected, dtype=torch.float16)

    def test_matmul(self):
        x = self._rand(shape=(32, 64), dtype=torch.float16)
        y = self._rand(shape=(64, 48), dtype=torch.float16)
        expected = torch.matmul(x.float(), y.float()).half()
        result = torch.matmul(x.npu(), y.npu())
        self._assert_close(result, expected, dtype=torch.float16)

    # ===================== Foreach =====================
    def test_foreach_sqrt(self):
        tensors = [self._rand_pos() for _ in range(4)]
        expected = [torch.sqrt(t) for t in tensors]
        result = torch._foreach_sqrt([t.npu() for t in tensors])
        for r, e in zip(result, expected):
            self._assert_close(r, e)

    def test_foreach_sqrt_(self):
        tensors = [self._rand_pos() for _ in range(4)]
        expected = [torch.sqrt(t) for t in tensors]
        npu_tensors = [t.npu() for t in tensors]
        torch._foreach_sqrt_(npu_tensors)
        for r, e in zip(npu_tensors, expected):
            self._assert_close(r, e)

    def test_foreach_mul_(self):
        tensors = [self._rand() for _ in range(4)]
        expected = [t * 2.0 for t in tensors]
        npu_tensors = [t.npu() for t in tensors]
        torch._foreach_mul_(npu_tensors, 2.0)
        for r, e in zip(npu_tensors, expected):
            self._assert_close(r, e)

    def test_foreach_add_(self):
        tensors = [self._rand() for _ in range(4)]
        expected = [t + 1.0 for t in tensors]
        npu_tensors = [t.npu() for t in tensors]
        torch._foreach_add_(npu_tensors, 1.0)
        for r, e in zip(npu_tensors, expected):
            self._assert_close(r, e)

    def test_foreach_div_scalar(self):
        tensors = [self._rand() for _ in range(4)]
        expected = [t / 3.0 for t in tensors]
        npu_tensors = [t.npu() for t in tensors]
        torch._foreach_div_(npu_tensors, 3.0)
        for r, e in zip(npu_tensors, expected):
            self._assert_close(r, e)

    def test_foreach_div_scalarlist(self):
        tensors = [self._rand() for _ in range(4)]
        scalars = [1.5, 2.0, 0.5, 3.0]
        expected = [t / s for t, s in zip(tensors, scalars)]
        npu_tensors = [t.npu() for t in tensors]
        torch._foreach_div_(npu_tensors, scalars)
        for r, e in zip(npu_tensors, expected):
            self._assert_close(r, e)

    def test_foreach_addcmul_(self):
        inp = [self._rand() for _ in range(4)]
        t1 = [self._rand() for _ in range(4)]
        t2 = [self._rand() for _ in range(4)]
        expected = [a + 0.5 * b * c for a, b, c in zip(inp, t1, t2)]
        npu_inp = [t.npu() for t in inp]
        torch._foreach_addcmul_(npu_inp, [t.npu() for t in t1], [t.npu() for t in t2], value=0.5)
        for r, e in zip(npu_inp, expected):
            self._assert_close(r, e)

    def test_foreach_addcdiv_(self):
        inp = [self._rand() for _ in range(4)]
        t1 = [self._rand() for _ in range(4)]
        t2 = [self._rand_pos() for _ in range(4)]
        expected = [a + 0.5 * b / c for a, b, c in zip(inp, t1, t2)]
        npu_inp = [t.npu() for t in inp]
        torch._foreach_addcdiv_(npu_inp, [t.npu() for t in t1], [t.npu() for t in t2], value=0.5)
        for r, e in zip(npu_inp, expected):
            self._assert_close(r, e)

    # ===================== Dtype =====================
    def test_fp16(self):
        x = self._rand(dtype=torch.float16)
        expected = (x.float() * 2.0 + 1.0).half()
        result = x.npu() * 2.0 + 1.0
        self._assert_close(result, expected, dtype=torch.float16)

    def test_bf16(self):
        x = self._rand(dtype=torch.bfloat16)
        expected = (x.float() * 2.0 + 1.0).bfloat16()
        result = x.npu() * 2.0 + 1.0
        self._assert_close(result, expected, dtype=torch.bfloat16)

    # ===================== Fusion graph =====================
    def test_fusion_chain(self):
        """Chain of ops fused into a single DVM kernel."""
        x, y = self._rand(), self._rand()
        expected = torch.relu(((x + y) * 2.0) - 1.0)
        x_npu, y_npu = x.npu(), y.npu()
        result = torch.relu(((x_npu + y_npu) * 2.0) - 1.0)
        self._assert_close(result, expected)

    def test_fusion_gelu_fwd_bwd(self):
        """Gelu forward + backward fusion."""
        x_cpu = self._rand().requires_grad_(True)
        x_npu = x_cpu.detach().clone().npu().requires_grad_(True)
        out_cpu = torch.nn.functional.gelu(x_cpu, approximate="tanh")
        out_npu = torch.nn.functional.gelu(x_npu, approximate="tanh")
        out_cpu.sum().backward()
        out_npu.sum().backward()
        self._assert_close(out_npu, out_cpu.detach())
        self._assert_close(x_npu.grad, x_cpu.grad)

    def test_fusion_with_matmul(self):
        """MatMul flushes the graph, then post-matmul ops start a new graph."""
        x = self._rand(shape=(32, 64), dtype=torch.float16)
        w = self._rand(shape=(64, 32), dtype=torch.float16)
        bias = self._rand(shape=(32,), dtype=torch.float16)
        expected = torch.relu(torch.mm(x.float(), w.float()).half() + bias)
        result = torch.relu(torch.mm(x.npu(), w.npu()) + bias.npu())
        self._assert_close(result, expected, dtype=torch.float16)

    # ===================== BatchNorm =====================
    def test_batch_norm_stats(self):
        x = torch.randn(2, 8, 4, 4, dtype=torch.float32)
        mean_cpu, invstd_cpu = torch.batch_norm_stats(x, 1e-5)
        mean_npu, invstd_npu = torch.batch_norm_stats(x.npu(), 1e-5)
        self._assert_close(mean_npu, mean_cpu)
        self._assert_close(invstd_npu, invstd_cpu)

    def test_batch_norm_elemt(self):
        x = torch.randn(2, 8, 4, 4, dtype=torch.float32)
        mean = torch.randn(8, dtype=torch.float32)
        invstd = torch.rand(8, dtype=torch.float32) + 0.1
        weight = torch.randn(8, dtype=torch.float32)
        bias = torch.randn(8, dtype=torch.float32)
        expected = torch.batch_norm_elemt(x, weight, bias, mean, invstd, 1e-5)
        result = torch.batch_norm_elemt(x.npu(), weight.npu(), bias.npu(), mean.npu(), invstd.npu(), 1e-5)
        self._assert_close(result, expected)


class TestDvmEdgeCases(unittest.TestCase):
    """Test edge cases and boundary conditions."""

    def test_empty_tensor(self):
        x = torch.randn(0, 4, device="npu")
        y = torch.randn(0, 4, device="npu")
        out = x + y
        self.assertEqual(out.shape, torch.Size([0, 4]))

    def test_scalar_tensor(self):
        """Scalar (0-dim) CPU tensor + NPU tensor: should fallback to op_api."""
        x = torch.tensor(3.14)
        y = torch.randn(4, 4)
        expected = x + y
        result = (x.npu() + y.npu())
        torch.testing.assert_close(result.cpu(), expected, atol=1e-5, rtol=1e-5)

    def test_non_contiguous_fallback(self):
        """Non-contiguous tensors should fall back to op_api."""
        x = torch.randn(8, 8)
        x_t = x.t()
        expected = torch.relu(x_t)
        result = torch.relu(x_t.npu())
        torch.testing.assert_close(result.cpu(), expected, atol=1e-5, rtol=1e-5)

    def test_int_tensor(self):
        """Int tensors supported for add, mul, abs, relu."""
        x = torch.randint(-10, 10, (4, 4), dtype=torch.int32)
        y = torch.randint(-10, 10, (4, 4), dtype=torch.int32)
        expected = x + y
        result = x.npu() + y.npu()
        torch.testing.assert_close(result.cpu(), expected)

    def test_large_tensor(self):
        x = torch.randn(1024, 1024)
        y = torch.randn(1024, 1024)
        expected = x + y
        result = x.npu() + y.npu()
        torch.testing.assert_close(result.cpu(), expected, atol=1e-5, rtol=1e-5)

    def test_inplace_chain(self):
        """Multiple inplace ops in sequence."""
        x = torch.randn(4, 128)
        expected = x.clone()
        expected.add_(1.0)
        expected.mul_(2.0)
        expected.relu_()

        x_npu = x.npu()
        x_npu.add_(1.0)
        x_npu.mul_(2.0)
        x_npu.relu_()
        torch.testing.assert_close(x_npu.cpu(), expected, atol=1e-5, rtol=1e-5)


class TestDvmDisableOps(unittest.TestCase):
    """Test op-level disable/enable flags.

    These tests must run in subprocesses because LazyFusionFlags is parsed once at startup.
    """

    def _run_subprocess(self, flags, code):
        env = os.environ.copy()
        env["ASCEND_LAZY_FUSION_FLAGS"] = flags
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env, capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0:
            self.fail(f"Subprocess failed:\nstdout: {result.stdout}\nstderr: {result.stderr}")

    def test_disable_specific_op(self):
        """--disable_ops=add should make add fallback to op_api."""
        self._run_subprocess(
            "--opt_level=2 --disable_ops=add",
            """
import torch, torch_npu
x = torch.randn(4, 4)
y = torch.randn(4, 4)
expected = x + y
result = x.npu() + y.npu()
torch.testing.assert_close(result.cpu(), expected, atol=1e-5, rtol=1e-5)
print("PASS")
"""
        )

    def test_enable_ops_only(self):
        """--enable_ops_only=mul should only fuse mul ops."""
        self._run_subprocess(
            "--opt_level=2 --enable_ops_only=mul",
            """
import torch, torch_npu
x = torch.randn(4, 4)
expected = x * 2.0
result = x.npu() * 2.0
torch.testing.assert_close(result.cpu(), expected, atol=1e-5, rtol=1e-5)
print("PASS")
"""
        )

    def test_dvm_disabled(self):
        """--opt_level=0 should disable DVM entirely."""
        self._run_subprocess(
            "--opt_level=0",
            """
import torch, torch_npu
x = torch.randn(4, 4)
expected = torch.relu(x)
result = torch.relu(x.npu())
torch.testing.assert_close(result.cpu(), expected, atol=1e-5, rtol=1e-5)
print("PASS")
"""
        )


if __name__ == "__main__":
    unittest.main()

"""Tests for DVM (Device Virtual Machine) lazy fusion.

DVM lazy fusion is enabled via ASCEND_LAZY_FUSION_FLAGS="--opt_level=2".
These tests verify that DVM-fused ops produce the same results as the
standard op_api path by comparing outputs with and without DVM enabled.

Usage:
    # Run all tests (DVM enabled automatically via setUp):
    python test_dvm_lazy_fusion.py

    # Run a specific test:
    python test_dvm_lazy_fusion.py TestDvmLazyFusion.test_add
"""

import os
import unittest

import torch
import torch_npu
import torch_npu.testing


def _enable_dvm():
    os.environ["ASCEND_LAZY_FUSION_FLAGS"] = "--opt_level=2 --synchronize"


def _disable_dvm():
    os.environ["ASCEND_LAZY_FUSION_FLAGS"] = "--opt_level=0"


def _dvm_enabled():
    flags = os.environ.get("ASCEND_LAZY_FUSION_FLAGS", "")
    return "opt_level=2" in flags or "opt_level=1" in flags


class TestDvmLazyFusion(unittest.TestCase):
    """Test DVM lazy fusion correctness by comparing against op_api results."""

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

    def _run_and_compare(self, fn, *args, dtype=torch.float32):
        """Run fn with DVM off to get reference, then with DVM on to get result."""
        # Reference: DVM disabled
        _disable_dvm()
        ref = fn(*args)

        # Result: DVM enabled
        _enable_dvm()
        out = fn(*args)

        atol, rtol = self._get_tol(dtype)
        if isinstance(ref, tuple):
            for r, o in zip(ref, out):
                torch.testing.assert_close(o, r, atol=atol, rtol=rtol)
        else:
            torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

    def _rand(self, shape=None, dtype=torch.float32, low=-1.0, high=1.0):
        if shape is None:
            shape = self.SHAPE
        return torch.randn(shape, dtype=dtype, device="npu") * (high - low) + low

    def _rand_pos(self, shape=None, dtype=torch.float32):
        if shape is None:
            shape = self.SHAPE
        return torch.rand(shape, dtype=dtype, device="npu") + 0.1

    # ===================== Unary =====================
    def test_abs(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.abs(a), x)

    def test_neg(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.neg(a), x)

    def test_sqrt(self):
        x = self._rand_pos()
        self._run_and_compare(lambda a: torch.sqrt(a), x)

    def test_exp(self):
        x = self._rand(low=-2.0, high=2.0)
        self._run_and_compare(lambda a: torch.exp(a), x)

    def test_exp_(self):
        x = self._rand(low=-2.0, high=2.0)
        def fn(a):
            a = a.clone()
            a.exp_()
            return a
        self._run_and_compare(fn, x)

    def test_reciprocal(self):
        x = self._rand_pos()
        self._run_and_compare(lambda a: torch.reciprocal(a), x)

    # ===================== Binary: add/sub/mul/div =====================
    def test_add(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.add(a, b), x, y)

    def test_add_alpha(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.add(a, b, alpha=2.5), x, y)

    def test_add_(self):
        x = self._rand()
        y = self._rand()
        def fn(a, b):
            a = a.clone()
            a.add_(b)
            return a
        self._run_and_compare(fn, x, y)

    def test_sub(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.sub(a, b), x, y)

    def test_sub_(self):
        x = self._rand()
        y = self._rand()
        def fn(a, b):
            a = a.clone()
            a.sub_(b)
            return a
        self._run_and_compare(fn, x, y)

    def test_mul_scalar(self):
        x = self._rand()
        self._run_and_compare(lambda a: a * 3.14, x)

    def test_mul_tensor(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: a * b, x, y)

    def test_mul_(self):
        x = self._rand()
        y = self._rand()
        def fn(a, b):
            a = a.clone()
            a.mul_(b)
            return a
        self._run_and_compare(fn, x, y)

    def test_div_scalar(self):
        x = self._rand()
        self._run_and_compare(lambda a: a / 2.0, x)

    def test_div_tensor(self):
        x = self._rand()
        y = self._rand_pos()
        self._run_and_compare(lambda a, b: a / b, x, y)

    def test_div_(self):
        x = self._rand()
        y = self._rand_pos()
        def fn(a, b):
            a = a.clone()
            a.div_(b)
            return a
        self._run_and_compare(fn, x, y)

    # ===================== Comparison =====================
    def test_eq_scalar(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.eq(a, 0.0), x)

    def test_eq_tensor(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.eq(a, a), x)

    def test_ne(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.ne(a, b), x, y)

    def test_gt(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.gt(a, 0.0), x)

    def test_ge(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.ge(a, b), x, y)

    def test_lt(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.lt(a, 0.0), x)

    def test_le(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.le(a, b), x, y)

    def test_maximum(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.maximum(a, b), x, y)

    def test_minimum(self):
        x = self._rand()
        y = self._rand()
        self._run_and_compare(lambda a, b: torch.minimum(a, b), x, y)

    # ===================== Activation =====================
    def test_sigmoid(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.sigmoid(a), x)

    def test_sigmoid_backward(self):
        x = self._rand().requires_grad_(True)
        def fn(a):
            a = a.clone().detach().requires_grad_(True)
            out = torch.sigmoid(a)
            out.sum().backward()
            return a.grad
        self._run_and_compare(fn, x)

    def test_gelu(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.nn.functional.gelu(a, approximate="tanh"), x)

    def test_gelu_backward(self):
        x = self._rand().requires_grad_(True)
        def fn(a):
            a = a.clone().detach().requires_grad_(True)
            out = torch.nn.functional.gelu(a, approximate="tanh")
            out.sum().backward()
            return a.grad
        self._run_and_compare(fn, x)

    def test_relu(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.relu(a), x)

    def test_relu_(self):
        x = self._rand()
        def fn(a):
            a = a.clone()
            torch.relu_(a)
            return a
        self._run_and_compare(fn, x)

    def test_silu(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.nn.functional.silu(a), x)

    def test_silu_backward(self):
        x = self._rand().requires_grad_(True)
        def fn(a):
            a = a.clone().detach().requires_grad_(True)
            out = torch.nn.functional.silu(a)
            out.sum().backward()
            return a.grad
        self._run_and_compare(fn, x)

    # ===================== Reduce =====================
    def test_sum_all(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.sum(a), x)

    def test_sum_dim(self):
        x = self._rand()
        self._run_and_compare(lambda a: torch.sum(a, dim=1, keepdim=True), x)

    def test_sum_multi_dim(self):
        x = self._rand(shape=(2, 4, 8))
        self._run_and_compare(lambda a: torch.sum(a, dim=[0, 2]), x)

    # ===================== MatMul =====================
    def test_mm(self):
        x = self._rand(shape=(32, 64), dtype=torch.float16)
        y = self._rand(shape=(64, 48), dtype=torch.float16)
        self._run_and_compare(lambda a, b: torch.mm(a, b), x, y, dtype=torch.float16)

    def test_bmm(self):
        x = self._rand(shape=(2, 32, 64), dtype=torch.float16)
        y = self._rand(shape=(2, 64, 48), dtype=torch.float16)
        self._run_and_compare(lambda a, b: torch.bmm(a, b), x, y, dtype=torch.float16)

    def test_matmul(self):
        x = self._rand(shape=(32, 64), dtype=torch.float16)
        y = self._rand(shape=(64, 48), dtype=torch.float16)
        self._run_and_compare(lambda a, b: torch.matmul(a, b), x, y, dtype=torch.float16)

    # ===================== Foreach =====================
    def test_foreach_sqrt(self):
        tensors = [self._rand_pos() for _ in range(4)]
        self._run_and_compare(lambda t: torch._foreach_sqrt(t), tensors)

    def test_foreach_sqrt_(self):
        tensors = [self._rand_pos() for _ in range(4)]
        def fn(t):
            t = [x.clone() for x in t]
            torch._foreach_sqrt_(t)
            return tuple(t)
        self._run_and_compare(fn, tensors)

    def test_foreach_mul_(self):
        tensors = [self._rand() for _ in range(4)]
        def fn(t):
            t = [x.clone() for x in t]
            torch._foreach_mul_(t, 2.0)
            return tuple(t)
        self._run_and_compare(fn, tensors)

    def test_foreach_add_(self):
        tensors = [self._rand() for _ in range(4)]
        def fn(t):
            t = [x.clone() for x in t]
            torch._foreach_add_(t, 1.0)
            return tuple(t)
        self._run_and_compare(fn, tensors)

    def test_foreach_div_scalar(self):
        tensors = [self._rand() for _ in range(4)]
        def fn(t):
            t = [x.clone() for x in t]
            torch._foreach_div_(t, 3.0)
            return tuple(t)
        self._run_and_compare(fn, tensors)

    def test_foreach_div_scalarlist(self):
        tensors = [self._rand() for _ in range(4)]
        scalars = [1.5, 2.0, 0.5, 3.0]
        def fn(t):
            t = [x.clone() for x in t]
            torch._foreach_div_(t, scalars)
            return tuple(t)
        self._run_and_compare(fn, tensors)

    def test_foreach_addcmul_(self):
        inp = [self._rand() for _ in range(4)]
        t1 = [self._rand() for _ in range(4)]
        t2 = [self._rand() for _ in range(4)]
        def fn(a, b, c):
            a = [x.clone() for x in a]
            torch._foreach_addcmul_(a, b, c, value=0.5)
            return tuple(a)
        self._run_and_compare(fn, inp, t1, t2)

    def test_foreach_addcdiv_(self):
        inp = [self._rand() for _ in range(4)]
        t1 = [self._rand() for _ in range(4)]
        t2 = [self._rand_pos() for _ in range(4)]
        def fn(a, b, c):
            a = [x.clone() for x in a]
            torch._foreach_addcdiv_(a, b, c, value=0.5)
            return tuple(a)
        self._run_and_compare(fn, inp, t1, t2)

    # ===================== Dtype =====================
    def test_dtype_fp16(self):
        for dtype in [torch.float16, torch.bfloat16, torch.float32]:
            x = self._rand(dtype=dtype)
            self._run_and_compare(lambda a: a * 2.0 + 1.0, x, dtype=dtype)

    def test_mixed_dtype(self):
        x = self._rand(dtype=torch.float16)
        y = self._rand(dtype=torch.float32)
        self._run_and_compare(lambda a, b: a.float() + b, x, y)

    # ===================== Fusion graph =====================
    def test_fusion_chain(self):
        """Test a chain of ops that should be fused into a single DVM kernel."""
        x = self._rand()
        y = self._rand()
        def fn(a, b):
            c = a + b
            c = c * 2.0
            c = torch.relu(c)
            c = c - 1.0
            return c
        self._run_and_compare(fn, x, y)

    def test_fusion_gelu_chain(self):
        """Test gelu forward + backward fusion."""
        x = self._rand()
        def fn(a):
            a = a.clone().detach().requires_grad_(True)
            out = torch.nn.functional.gelu(a, approximate="tanh")
            loss = out.sum()
            loss.backward()
            return out.detach(), a.grad
        self._run_and_compare(fn, x)

    def test_fusion_with_matmul(self):
        """MatMul should flush the graph, then start a new one."""
        x = self._rand(shape=(32, 64), dtype=torch.float16)
        w = self._rand(shape=(64, 32), dtype=torch.float16)
        bias = self._rand(shape=(32,), dtype=torch.float16)
        def fn(a, b, c):
            out = torch.mm(a, b)
            out = out + c
            out = torch.relu(out)
            return out
        self._run_and_compare(fn, x, w, bias, dtype=torch.float16)

    # ===================== BatchNorm =====================
    def test_batch_norm_stats(self):
        x = torch.randn(2, 8, 4, 4, dtype=torch.float32, device="npu")
        self._run_and_compare(lambda a: torch.batch_norm_stats(a, 1e-5), x)

    def test_batch_norm_elemt(self):
        x = torch.randn(2, 8, 4, 4, dtype=torch.float32, device="npu")
        mean = torch.randn(8, dtype=torch.float32, device="npu")
        invstd = torch.rand(8, dtype=torch.float32, device="npu") + 0.1
        weight = torch.randn(8, dtype=torch.float32, device="npu")
        bias = torch.randn(8, dtype=torch.float32, device="npu")
        self._run_and_compare(
            lambda a, m, i, w, b: torch.batch_norm_elemt(a, w, b, m, i, 1e-5),
            x, mean, invstd, weight, bias
        )


class TestDvmDisableOps(unittest.TestCase):
    """Test DVM op-level disable/enable flags."""

    def test_disable_specific_op(self):
        """--disable_ops=add should make add fallback to op_api."""
        os.environ["ASCEND_LAZY_FUSION_FLAGS"] = "--opt_level=2 --synchronize --disable_ops=add"
        x = torch.randn(4, 4, device="npu")
        y = torch.randn(4, 4, device="npu")
        # Should still produce correct results (falls back to op_api)
        out = x + y
        ref = x.cpu() + y.cpu()
        torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)

    def test_enable_ops_only(self):
        """--enable_ops_only=mul should only fuse mul ops."""
        os.environ["ASCEND_LAZY_FUSION_FLAGS"] = "--opt_level=2 --synchronize --enable_ops_only=mul"
        x = torch.randn(4, 4, device="npu")
        out = x * 2.0
        ref = x.cpu() * 2.0
        torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)


class TestDvmEdgeCases(unittest.TestCase):
    """Test edge cases and boundary conditions."""

    def setUp(self):
        _enable_dvm()

    def tearDown(self):
        _disable_dvm()

    def test_empty_tensor(self):
        x = torch.randn(0, 4, device="npu")
        y = torch.randn(0, 4, device="npu")
        out = x + y
        self.assertEqual(out.shape, torch.Size([0, 4]))

    def test_scalar_tensor(self):
        x = torch.tensor(3.14, device="npu")
        y = torch.randn(4, 4, device="npu")
        out = x + y
        ref = x.cpu() + y.cpu()
        torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)

    def test_non_contiguous_fallback(self):
        """Non-contiguous tensors should fall back to op_api."""
        x = torch.randn(8, 8, device="npu").t()  # non-contiguous
        self.assertFalse(x.is_contiguous())
        out = torch.relu(x)
        ref = torch.relu(x.cpu())
        torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)

    def test_int_tensor(self):
        """Int tensors should be handled for supported ops (add, mul, abs, relu)."""
        x = torch.randint(-10, 10, (4, 4), dtype=torch.int32, device="npu")
        y = torch.randint(-10, 10, (4, 4), dtype=torch.int32, device="npu")
        out = x + y
        ref = x.cpu() + y.cpu()
        torch.testing.assert_close(out.cpu(), ref)

    def test_large_tensor(self):
        x = torch.randn(1024, 1024, device="npu")
        y = torch.randn(1024, 1024, device="npu")
        out = x + y
        ref = x.cpu() + y.cpu()
        torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)

    def test_inplace_chain(self):
        """Multiple inplace ops in sequence."""
        x = torch.randn(4, 128, device="npu")
        ref = x.cpu().clone()

        _disable_dvm()
        ref.add_(1.0)
        ref.mul_(2.0)
        ref.relu_()

        _enable_dvm()
        x.add_(1.0)
        x.mul_(2.0)
        x.relu_()

        torch.testing.assert_close(x.cpu(), ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

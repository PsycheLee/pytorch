#!/usr/bin/env python3
"""
CPU Eager 验证测试（自动生成，不要手动编辑）。
纯 CPU 前向，用于离线验证生成代码结构是否正确。
不涉及 graph capture，不需要 NPU/CUDA。
"""

import gc
import os
import sys
import traceback
import torch
from torch.testing._internal.common_utils import run_tests, TestCase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _cpu_op(name):
    """根据算子名获取可调用函数。"""
    if hasattr(torch, name):
        return getattr(torch, name)
    if hasattr(torch.nn.functional, name):
        return getattr(torch.nn.functional, name)
    if hasattr(torch.ops.aten, name):
        return getattr(torch.ops.aten, name)
    raise RuntimeError(f"Cannot find op: {name}")


class TestCpuEagerVerify(TestCase):
    """CPU Eager 验证。"""

    def test_cpu_aten__adaptive_avg_pool2d(self):
        """[cpu_eager] aten::_adaptive_avg_pool2d"""
        op_fn = _cpu_op("_adaptive_avg_pool2d")
        # 创建输入
        t_self = torch.randn([1, 3, 32, 32], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__adaptive_avg_pool3d(self):
        """[cpu_eager] aten::_adaptive_avg_pool3d"""
        op_fn = _cpu_op("_adaptive_avg_pool3d")
        # 创建输入
        t_self = torch.randn([1, 3, 8, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 3)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__add_relu_Tensor(self):
        """[cpu_eager] aten::_add_relu.Tensor"""
        op_fn = _cpu_op("_add_relu")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        other = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__aminmax(self):
        """[cpu_eager] aten::_aminmax"""
        op_fn = _cpu_op("_aminmax")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__aminmax_dim(self):
        """[cpu_eager] aten::_aminmax.dim"""
        op_fn = _cpu_op("_aminmax")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__fft_r2c(self):
        """[cpu_eager] aten::_fft_r2c"""
        op_fn = _cpu_op("_fft_r2c")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [0], 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__linalg_svd_U(self):
        """[cpu_eager] aten::_linalg_svd.U"""
        op_fn = _cpu_op("_linalg_svd")
        # 创建输入
        A = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(A, False, True, driver=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if A.grad is not None:
                self.assertFalse(A.grad.isnan().all(), "A.grad is all NaN")

    def test_cpu_aten__log_softmax(self):
        """[cpu_eager] aten::_log_softmax"""
        op_fn = _cpu_op("_log_softmax")
        # 创建输入
        t_self = torch.randn([4, 16, 32], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__pdist_forward(self):
        """[cpu_eager] aten::_pdist_forward"""
        op_fn = _cpu_op("_pdist_forward")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__softmax(self):
        """[cpu_eager] aten::_softmax"""
        op_fn = _cpu_op("_softmax")
        # 创建输入
        t_self = torch.randn([4, 16, 32], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__prelu_kernel(self):
        """[cpu_eager] aten::_prelu_kernel"""
        op_fn = _cpu_op("_prelu_kernel")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        weight = torch.randn([1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, weight)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__unique(self):
        """[cpu_eager] aten::_unique"""
        op_fn = _cpu_op("_unique")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, True, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__unique2(self):
        """[cpu_eager] aten::_unique2"""
        op_fn = _cpu_op("_unique2")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, True, False, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__weight_norm(self):
        """[cpu_eager] aten::_weight_norm"""
        op_fn = _cpu_op("_weight_norm")
        # 创建输入
        v = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        g = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(v, g, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_abs(self):
        """[cpu_eager] aten::abs"""
        op_fn = _cpu_op("abs")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_acos(self):
        """[cpu_eager] aten::acos"""
        op_fn = _cpu_op("acos")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_acosh(self):
        """[cpu_eager] aten::acosh"""
        op_fn = _cpu_op("acosh")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_adaptive_avg_pool2d(self):
        """[cpu_eager] aten::adaptive_avg_pool2d"""
        op_fn = _cpu_op("adaptive_avg_pool2d")
        # 创建输入
        t_self = torch.randn([1, 3, 32, 32], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, [4] * 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_adaptive_max_pool2d(self):
        """[cpu_eager] aten::adaptive_max_pool2d"""
        op_fn = _cpu_op("adaptive_max_pool2d")
        # 创建输入
        t_self = torch.randn([1, 3, 32, 32], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_adaptive_max_pool3d(self):
        """[cpu_eager] aten::adaptive_max_pool3d"""
        op_fn = _cpu_op("adaptive_max_pool3d")
        # 创建输入
        t_self = torch.randn([1, 3, 8, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 3)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_add_Scalar(self):
        """[cpu_eager] aten::add.Scalar"""
        op_fn = _cpu_op("add")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_add_Tensor(self):
        """[cpu_eager] aten::add.Tensor"""
        op_fn = _cpu_op("add")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_addbmm(self):
        """[cpu_eager] aten::addbmm"""
        op_fn = _cpu_op("addbmm")
        # 创建输入
        t_self = torch.randn([5, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        batch1 = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        batch2 = torch.randn([5, 5, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, batch1, batch2, beta=1, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if batch1.grad is not None:
                self.assertFalse(batch1.grad.isnan().all(), "batch1.grad is all NaN")
            if batch2.grad is not None:
                self.assertFalse(batch2.grad.isnan().all(), "batch2.grad is all NaN")

    def test_cpu_aten_addcdiv(self):
        """[cpu_eager] aten::addcdiv"""
        op_fn = _cpu_op("addcdiv")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        tensor1 = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        tensor2 = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, tensor1, tensor2, value=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if tensor1.grad is not None:
                self.assertFalse(tensor1.grad.isnan().all(), "tensor1.grad is all NaN")
            if tensor2.grad is not None:
                self.assertFalse(tensor2.grad.isnan().all(), "tensor2.grad is all NaN")

    def test_cpu_aten_addcmul(self):
        """[cpu_eager] aten::addcmul"""
        op_fn = _cpu_op("addcmul")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        tensor1 = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        tensor2 = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, tensor1, tensor2, value=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if tensor1.grad is not None:
                self.assertFalse(tensor1.grad.isnan().all(), "tensor1.grad is all NaN")
            if tensor2.grad is not None:
                self.assertFalse(tensor2.grad.isnan().all(), "tensor2.grad is all NaN")

    def test_cpu_aten_addmm(self):
        """[cpu_eager] aten::addmm"""
        op_fn = _cpu_op("addmm")
        # 创建输入
        t_self = torch.randn([2, 3], dtype=torch.float32, device="cpu", requires_grad=True)
        mat1 = torch.randn([2, 2], dtype=torch.float32, device="cpu", requires_grad=True)
        mat2 = torch.randn([2, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, mat1, mat2, beta=1, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mat1.grad is not None:
                self.assertFalse(mat1.grad.isnan().all(), "mat1.grad is all NaN")
            if mat2.grad is not None:
                self.assertFalse(mat2.grad.isnan().all(), "mat2.grad is all NaN")

    def test_cpu_aten_addmv(self):
        """[cpu_eager] aten::addmv"""
        op_fn = _cpu_op("addmv")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)
        mat = torch.randn([5, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        vec = torch.randn([10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, mat, vec, beta=1, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mat.grad is not None:
                self.assertFalse(mat.grad.isnan().all(), "mat.grad is all NaN")
            if vec.grad is not None:
                self.assertFalse(vec.grad.isnan().all(), "vec.grad is all NaN")

    def test_cpu_aten_addr(self):
        """[cpu_eager] aten::addr"""
        op_fn = _cpu_op("addr")
        # 创建输入
        t_self = torch.randn([5, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        vec1 = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)
        vec2 = torch.randn([10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, vec1, vec2, beta=1, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if vec1.grad is not None:
                self.assertFalse(vec1.grad.isnan().all(), "vec1.grad is all NaN")
            if vec2.grad is not None:
                self.assertFalse(vec2.grad.isnan().all(), "vec2.grad is all NaN")

    def test_cpu_aten_all(self):
        """[cpu_eager] aten::all"""
        op_fn = _cpu_op("all")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_all_dim(self):
        """[cpu_eager] aten::all.dim"""
        op_fn = _cpu_op("all")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_amax(self):
        """[cpu_eager] aten::amax"""
        op_fn = _cpu_op("amax")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [], False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_amin(self):
        """[cpu_eager] aten::amin"""
        op_fn = _cpu_op("amin")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [], False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_aminmax(self):
        """[cpu_eager] aten::aminmax"""
        op_fn = _cpu_op("aminmax")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, dim=None, keepdim=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_angle(self):
        """[cpu_eager] aten::angle"""
        op_fn = _cpu_op("angle")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_any(self):
        """[cpu_eager] aten::any"""
        op_fn = _cpu_op("any")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_any_dim(self):
        """[cpu_eager] aten::any.dim"""
        op_fn = _cpu_op("any")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_argmin(self):
        """[cpu_eager] aten::argmin"""
        op_fn = _cpu_op("argmin")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, None, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_argsort(self):
        """[cpu_eager] aten::argsort"""
        op_fn = _cpu_op("argsort")
        # 创建输入
        t_self = torch.randn([8000], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, -1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_argsort_stable(self):
        """[cpu_eager] aten::argsort.stable"""
        op_fn = _cpu_op("argsort")
        # 创建输入
        t_self = torch.randn([8000], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, stable=False, dim=-1, descending=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_asin(self):
        """[cpu_eager] aten::asin"""
        op_fn = _cpu_op("asin")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_asinh(self):
        """[cpu_eager] aten::asinh"""
        op_fn = _cpu_op("asinh")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_atan(self):
        """[cpu_eager] aten::atan"""
        op_fn = _cpu_op("atan")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_atan2(self):
        """[cpu_eager] aten::atan2"""
        op_fn = _cpu_op("atan2")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_atanh(self):
        """[cpu_eager] aten::atanh"""
        op_fn = _cpu_op("atanh")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_avg_pool2d(self):
        """[cpu_eager] aten::avg_pool2d"""
        op_fn = _cpu_op("avg_pool2d")
        # 创建输入
        t_self = torch.randn([1, 3, 9, 9], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 3, 1, 1, False, True, 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_avg_pool3d(self):
        """[cpu_eager] aten::avg_pool3d"""
        op_fn = _cpu_op("avg_pool3d")
        # 创建输入
        t_self = torch.randn([2, 3, 3, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [2, 2, 2], [], 0, False, True, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_baddbmm(self):
        """[cpu_eager] aten::baddbmm"""
        op_fn = _cpu_op("baddbmm")
        # 创建输入
        t_self = torch.randn([5, 5, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        batch1 = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        batch2 = torch.randn([5, 5, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, batch1, batch2, beta=1, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if batch1.grad is not None:
                self.assertFalse(batch1.grad.isnan().all(), "batch1.grad is all NaN")
            if batch2.grad is not None:
                self.assertFalse(batch2.grad.isnan().all(), "batch2.grad is all NaN")

    def test_cpu_aten_binary_cross_entropy_with_logits(self):
        """[cpu_eager] aten::binary_cross_entropy_with_logits"""
        op_fn = _cpu_op("binary_cross_entropy_with_logits")
        # 创建输入
        t_self = torch.randn([1], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randn([1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, target, None, None, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten_bincount(self):
        """[cpu_eager] aten::bincount"""
        op_fn = _cpu_op("bincount")
        # 创建输入
        t_self = torch.randint(0, 10, [5], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, weights=None, minlength=0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_and_Scalar(self):
        """[cpu_eager] aten::bitwise_and.Scalar"""
        op_fn = _cpu_op("bitwise_and")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_and_Tensor(self):
        """[cpu_eager] aten::bitwise_and.Tensor"""
        op_fn = _cpu_op("bitwise_and")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")
        other = torch.randint(0, 10, [5], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_not(self):
        """[cpu_eager] aten::bitwise_not"""
        op_fn = _cpu_op("bitwise_not")
        # 创建输入
        t_self = torch.randint(0, 10, [20], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_or_Scalar(self):
        """[cpu_eager] aten::bitwise_or.Scalar"""
        op_fn = _cpu_op("bitwise_or")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_or_Tensor(self):
        """[cpu_eager] aten::bitwise_or.Tensor"""
        op_fn = _cpu_op("bitwise_or")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")
        other = torch.randint(0, 10, [5], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_xor_Scalar(self):
        """[cpu_eager] aten::bitwise_xor.Scalar"""
        op_fn = _cpu_op("bitwise_xor")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_xor_Tensor(self):
        """[cpu_eager] aten::bitwise_xor.Tensor"""
        op_fn = _cpu_op("bitwise_xor")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")
        other = torch.randint(0, 10, [5], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bmm(self):
        """[cpu_eager] aten::bmm"""
        op_fn = _cpu_op("bmm")
        # 创建输入
        t_self = torch.randn([10, 5, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        mat2 = torch.randn([10, 10, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, mat2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mat2.grad is not None:
                self.assertFalse(mat2.grad.isnan().all(), "mat2.grad is all NaN")

    def test_cpu_aten_bucketize_Scalar(self):
        """[cpu_eager] aten::bucketize.Scalar"""
        op_fn = _cpu_op("bucketize")
        # 创建输入
        boundaries = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, boundaries, out_int32=False, right=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bucketize_Tensor(self):
        """[cpu_eager] aten::bucketize.Tensor"""
        op_fn = _cpu_op("bucketize")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu")
        boundaries = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, boundaries, out_int32=False, right=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_cat(self):
        """[cpu_eager] aten::cat"""
        op_fn = _cpu_op("cat")
        # 创建输入
        tensors = [torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True), torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)]

        # 前向
        out = op_fn(tensors, dim=-1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性

    def test_cpu_aten_cat_names(self):
        """[cpu_eager] aten::cat.names"""
        op_fn = _cpu_op("cat")
        # 创建输入
        tensors = [torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True), torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)]

        # 前向
        out = op_fn(tensors, dim=-1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性

    def test_cpu_aten_cdist(self):
        """[cpu_eager] aten::cdist"""
        op_fn = _cpu_op("cdist")
        # 创建输入
        x1 = torch.randn([5, 5, 2], dtype=torch.float32, device="cpu", requires_grad=True)
        x2 = torch.randn([5, 6, 2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(x1, x2, 0.0, 'use_mm_for_euclid_dist')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if x1.grad is not None:
                self.assertFalse(x1.grad.isnan().all(), "x1.grad is all NaN")
            if x2.grad is not None:
                self.assertFalse(x2.grad.isnan().all(), "x2.grad is all NaN")

    def test_cpu_aten_ceil(self):
        """[cpu_eager] aten::ceil"""
        op_fn = _cpu_op("ceil")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_celu(self):
        """[cpu_eager] aten::celu"""
        op_fn = _cpu_op("celu")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1.0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_channel_shuffle(self):
        """[cpu_eager] aten::channel_shuffle"""
        op_fn = _cpu_op("channel_shuffle")
        # 创建输入
        t_self = torch.randn([1, 4, 4, 4], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 4)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_clamp(self):
        """[cpu_eager] aten::clamp"""
        op_fn = _cpu_op("clamp")
        # 创建输入
        t_self = torch.randn([5, 10, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, min=-1.0, max=1.0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_clamp_max(self):
        """[cpu_eager] aten::clamp_max"""
        op_fn = _cpu_op("clamp_max")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_clamp_max_Tensor(self):
        """[cpu_eager] aten::clamp_max.Tensor"""
        op_fn = _cpu_op("clamp_max")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        max = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, max)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if max.grad is not None:
                self.assertFalse(max.grad.isnan().all(), "max.grad is all NaN")

    def test_cpu_aten_clamp_min(self):
        """[cpu_eager] aten::clamp_min"""
        op_fn = _cpu_op("clamp_min")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_clamp_min_Tensor(self):
        """[cpu_eager] aten::clamp_min.Tensor"""
        op_fn = _cpu_op("clamp_min")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        min = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, min)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if min.grad is not None:
                self.assertFalse(min.grad.isnan().all(), "min.grad is all NaN")

    def test_cpu_aten_complex(self):
        """[cpu_eager] aten::complex"""
        op_fn = _cpu_op("complex")
        # 创建输入
        real = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        imag = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(real, imag)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if real.grad is not None:
                self.assertFalse(real.grad.isnan().all(), "real.grad is all NaN")
            if imag.grad is not None:
                self.assertFalse(imag.grad.isnan().all(), "imag.grad is all NaN")

    def test_cpu_aten_constant_pad_nd(self):
        """[cpu_eager] aten::constant_pad_nd"""
        op_fn = _cpu_op("constant_pad_nd")
        # 创建输入
        t_self = torch.randn([1, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [2, 2], 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_cos(self):
        """[cpu_eager] aten::cos"""
        op_fn = _cpu_op("cos")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_cosh(self):
        """[cpu_eager] aten::cosh"""
        op_fn = _cpu_op("cosh")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_count_nonzero(self):
        """[cpu_eager] aten::count_nonzero"""
        op_fn = _cpu_op("count_nonzero")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_count_nonzero_dim_IntList(self):
        """[cpu_eager] aten::count_nonzero.dim_IntList"""
        op_fn = _cpu_op("count_nonzero")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, [0])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_cumsum(self):
        """[cpu_eager] aten::cumsum"""
        op_fn = _cpu_op("cumsum")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_div_Scalar(self):
        """[cpu_eager] aten::div.Scalar"""
        op_fn = _cpu_op("div")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, rounding_mode='floor', other=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_div_Scalar_mode(self):
        """[cpu_eager] aten::div.Scalar_mode"""
        op_fn = _cpu_op("div")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, rounding_mode='floor', other=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_div_Tensor(self):
        """[cpu_eager] aten::div.Tensor"""
        op_fn = _cpu_op("div")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other, rounding_mode='floor')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_div_Tensor_mode(self):
        """[cpu_eager] aten::div.Tensor_mode"""
        op_fn = _cpu_op("div")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other, rounding_mode='floor')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_dot(self):
        """[cpu_eager] aten::dot"""
        op_fn = _cpu_op("dot")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)
        tensor = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, tensor)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if tensor.grad is not None:
                self.assertFalse(tensor.grad.isnan().all(), "tensor.grad is all NaN")

    def test_cpu_aten_embedding(self):
        """[cpu_eager] aten::embedding"""
        op_fn = _cpu_op("embedding")
        # 创建输入
        weight = torch.randn([32, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(weight, indices, -1, False, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")
            if indices.grad is not None:
                self.assertFalse(indices.grad.isnan().all(), "indices.grad is all NaN")

    def test_cpu_aten_eq_Scalar(self):
        """[cpu_eager] aten::eq.Scalar"""
        op_fn = _cpu_op("eq")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_eq_Tensor(self):
        """[cpu_eager] aten::eq.Tensor"""
        op_fn = _cpu_op("eq")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_erf(self):
        """[cpu_eager] aten::erf"""
        op_fn = _cpu_op("erf")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_erfc(self):
        """[cpu_eager] aten::erfc"""
        op_fn = _cpu_op("erfc")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_erfinv(self):
        """[cpu_eager] aten::erfinv"""
        op_fn = _cpu_op("erfinv")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_exp(self):
        """[cpu_eager] aten::exp"""
        op_fn = _cpu_op("exp")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_exp2(self):
        """[cpu_eager] aten::exp2"""
        op_fn = _cpu_op("exp2")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_expm1(self):
        """[cpu_eager] aten::expm1"""
        op_fn = _cpu_op("expm1")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_fftshift(self):
        """[cpu_eager] aten::fft_fftshift"""
        op_fn = _cpu_op("fft_fftshift")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_fft_ifftshift(self):
        """[cpu_eager] aten::fft_ifftshift"""
        op_fn = _cpu_op("fft_ifftshift")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_flip(self):
        """[cpu_eager] aten::flip"""
        op_fn = _cpu_op("flip")
        # 创建输入
        t_self = torch.randn([5, 10, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, dims=[0, 1, 2])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_floor(self):
        """[cpu_eager] aten::floor"""
        op_fn = _cpu_op("floor")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_floor_divide(self):
        """[cpu_eager] aten::floor_divide"""
        op_fn = _cpu_op("floor_divide")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_floor_divide_Scalar(self):
        """[cpu_eager] aten::floor_divide.Scalar"""
        op_fn = _cpu_op("floor_divide")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_fmod_Scalar(self):
        """[cpu_eager] aten::fmod.Scalar"""
        op_fn = _cpu_op("fmod")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fmod_Tensor(self):
        """[cpu_eager] aten::fmod.Tensor"""
        op_fn = _cpu_op("fmod")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_frac(self):
        """[cpu_eager] aten::frac"""
        op_fn = _cpu_op("frac")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_gather(self):
        """[cpu_eager] aten::gather"""
        op_fn = _cpu_op("gather")
        # 创建输入
        t_self = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [5, 5], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, 0, index, sparse_grad=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")

    def test_cpu_aten_ge_Scalar(self):
        """[cpu_eager] aten::ge.Scalar"""
        op_fn = _cpu_op("ge")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_ge_Tensor(self):
        """[cpu_eager] aten::ge.Tensor"""
        op_fn = _cpu_op("ge")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_gelu(self):
        """[cpu_eager] aten::gelu"""
        op_fn = _cpu_op("gelu")
        # 创建输入
        t_self = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, approximate='none')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_glu(self):
        """[cpu_eager] aten::glu"""
        op_fn = _cpu_op("glu")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_grid_sampler_2d(self):
        """[cpu_eager] aten::grid_sampler_2d"""
        op_fn = _cpu_op("grid_sampler_2d")
        # 创建输入
        t_input = torch.randn([2, 3, 5, 20], dtype=torch.float32, device="cpu", requires_grad=True)
        grid = torch.randn([2, 13, 10, 2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, grid, 0, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if grid.grad is not None:
                self.assertFalse(grid.grad.isnan().all(), "grid.grad is all NaN")

    def test_cpu_aten_grid_sampler_3d(self):
        """[cpu_eager] aten::grid_sampler_3d"""
        op_fn = _cpu_op("grid_sampler_3d")
        # 创建输入
        t_input = torch.randn([1, 1, 2, 2, 2], dtype=torch.float32, device="cpu", requires_grad=True)
        grid = torch.randn([1, 1, 1, 1, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, grid, 0, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if grid.grad is not None:
                self.assertFalse(grid.grad.isnan().all(), "grid.grad is all NaN")

    def test_cpu_aten_gt_Scalar(self):
        """[cpu_eager] aten::gt.Scalar"""
        op_fn = _cpu_op("gt")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_gt_Tensor(self):
        """[cpu_eager] aten::gt.Tensor"""
        op_fn = _cpu_op("gt")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_hardshrink(self):
        """[cpu_eager] aten::hardshrink"""
        op_fn = _cpu_op("hardshrink")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, lambd=-0.5)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_hardsigmoid(self):
        """[cpu_eager] aten::hardsigmoid"""
        op_fn = _cpu_op("hardsigmoid")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_hardswish(self):
        """[cpu_eager] aten::hardswish"""
        op_fn = _cpu_op("hardswish")
        # 创建输入
        t_self = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_hardtanh(self):
        """[cpu_eager] aten::hardtanh"""
        op_fn = _cpu_op("hardtanh")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, min_val=-0.5, max_val=0.5)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_histc(self):
        """[cpu_eager] aten::histc"""
        op_fn = _cpu_op("histc")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, min=0, max=0, bins=100)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_index_add(self):
        """[cpu_eager] aten::index_add"""
        op_fn = _cpu_op("index_add")
        # 创建输入
        t_self = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [3], dtype=torch.int64, device="cpu")
        source = torch.randn([3, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, index, source, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")
            if source.grad is not None:
                self.assertFalse(source.grad.isnan().all(), "source.grad is all NaN")

    def test_cpu_aten_index_copy(self):
        """[cpu_eager] aten::index_copy"""
        op_fn = _cpu_op("index_copy")
        # 创建输入
        t_self = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [3], dtype=torch.int64, device="cpu")
        source = torch.randn([3, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, index, source)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")
            if source.grad is not None:
                self.assertFalse(source.grad.isnan().all(), "source.grad is all NaN")

    def test_cpu_aten_index_fill_int_Scalar(self):
        """[cpu_eager] aten::index_fill.int_Scalar"""
        op_fn = _cpu_op("index_fill")
        # 创建输入
        t_self = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [3], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, 0, index, -1.0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")

    def test_cpu_aten_index_fill_int_Tensor(self):
        """[cpu_eager] aten::index_fill.int_Tensor"""
        op_fn = _cpu_op("index_fill")
        # 创建输入
        t_self = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [3], dtype=torch.int64, device="cpu")
        value = torch.randn([], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, index, value)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")
            if value.grad is not None:
                self.assertFalse(value.grad.isnan().all(), "value.grad is all NaN")

    def test_cpu_aten_index_select(self):
        """[cpu_eager] aten::index_select"""
        op_fn = _cpu_op("index_select")
        # 创建输入
        t_self = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [3], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, 0, index)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")

    def test_cpu_aten_inverse(self):
        """[cpu_eager] aten::inverse"""
        op_fn = _cpu_op("inverse")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_isclose(self):
        """[cpu_eager] aten::isclose"""
        op_fn = _cpu_op("isclose")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other, 1e-05, 1e-08, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_isfinite(self):
        """[cpu_eager] aten::isfinite"""
        op_fn = _cpu_op("isfinite")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_isin_Tensor_Scalar(self):
        """[cpu_eager] aten::isin.Tensor_Scalar"""
        op_fn = _cpu_op("isin")
        # 创建输入
        element = torch.randn([20], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(element, 1, assume_unique=False, invert=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_im2col(self):
        """[cpu_eager] aten::im2col"""
        op_fn = _cpu_op("im2col")
        # 创建输入
        t_self = torch.randn([2, 3, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, 1, 0, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_kthvalue(self):
        """[cpu_eager] aten::kthvalue"""
        op_fn = _cpu_op("kthvalue")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, -1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_kthvalue_values(self):
        """[cpu_eager] aten::kthvalue.values"""
        op_fn = _cpu_op("kthvalue")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, -1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_l1_loss(self):
        """[cpu_eager] aten::l1_loss"""
        op_fn = _cpu_op("l1_loss")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, target, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten_le_Scalar(self):
        """[cpu_eager] aten::le.Scalar"""
        op_fn = _cpu_op("le")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_le_Tensor(self):
        """[cpu_eager] aten::le.Tensor"""
        op_fn = _cpu_op("le")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_leaky_relu(self):
        """[cpu_eager] aten::leaky_relu"""
        op_fn = _cpu_op("leaky_relu")
        # 创建输入
        t_self = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0.01)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_lerp_Scalar(self):
        """[cpu_eager] aten::lerp.Scalar"""
        op_fn = _cpu_op("lerp")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        end = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, end, 0.4)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if end.grad is not None:
                self.assertFalse(end.grad.isnan().all(), "end.grad is all NaN")

    def test_cpu_aten_lerp_Tensor(self):
        """[cpu_eager] aten::lerp.Tensor"""
        op_fn = _cpu_op("lerp")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        end = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, end, weight)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if end.grad is not None:
                self.assertFalse(end.grad.isnan().all(), "end.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_linalg_cross(self):
        """[cpu_eager] aten::linalg_cross"""
        op_fn = _cpu_op("linalg_cross")
        # 创建输入
        t_self = torch.randn([5, 3], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other, dim=-1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_linalg_qr(self):
        """[cpu_eager] aten::linalg_qr"""
        op_fn = _cpu_op("linalg_qr")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 'reduced')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_linalg_solve_triangular(self):
        """[cpu_eager] aten::linalg_solve_triangular"""
        op_fn = _cpu_op("linalg_solve_triangular")
        # 创建输入
        t_self = torch.randn([3, 3], dtype=torch.float32, device="cpu", requires_grad=True)
        B = torch.randn([3, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, B, upper=False, left=True, unitriangular=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if B.grad is not None:
                self.assertFalse(B.grad.isnan().all(), "B.grad is all NaN")

    def test_cpu_aten_linalg_vector_norm(self):
        """[cpu_eager] aten::linalg_vector_norm"""
        op_fn = _cpu_op("linalg_vector_norm")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, None, False, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_log(self):
        """[cpu_eager] aten::log"""
        op_fn = _cpu_op("log")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_log10(self):
        """[cpu_eager] aten::log10"""
        op_fn = _cpu_op("log10")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_log1p(self):
        """[cpu_eager] aten::log1p"""
        op_fn = _cpu_op("log1p")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_log2(self):
        """[cpu_eager] aten::log2"""
        op_fn = _cpu_op("log2")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_log_sigmoid(self):
        """[cpu_eager] aten::log_sigmoid"""
        op_fn = _cpu_op("log_sigmoid")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_log_sigmoid_forward(self):
        """[cpu_eager] aten::log_sigmoid_forward"""
        op_fn = _cpu_op("log_sigmoid_forward")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_logaddexp(self):
        """[cpu_eager] aten::logaddexp"""
        op_fn = _cpu_op("logaddexp")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_logaddexp2(self):
        """[cpu_eager] aten::logaddexp2"""
        op_fn = _cpu_op("logaddexp2")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_logical_and(self):
        """[cpu_eager] aten::logical_and"""
        op_fn = _cpu_op("logical_and")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_logical_not(self):
        """[cpu_eager] aten::logical_not"""
        op_fn = _cpu_op("logical_not")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_logical_or(self):
        """[cpu_eager] aten::logical_or"""
        op_fn = _cpu_op("logical_or")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_logical_xor(self):
        """[cpu_eager] aten::logical_xor"""
        op_fn = _cpu_op("logical_xor")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_logsumexp(self):
        """[cpu_eager] aten::logsumexp"""
        op_fn = _cpu_op("logsumexp")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [1], False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_logsumexp_names(self):
        """[cpu_eager] aten::logsumexp.names"""
        op_fn = _cpu_op("logsumexp")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [1])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_lstm_cell(self):
        """[cpu_eager] aten::lstm_cell"""
        op_fn = _cpu_op("lstm_cell")
        # 创建输入
        t_input = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        hx = [torch.randn([4, 16], dtype=torch.float32, device="cpu"), torch.randn([4, 16], dtype=torch.float32, device="cpu")]
        w_ih = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        w_hh = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_input, hx, w_ih, w_hh, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_lt_Scalar(self):
        """[cpu_eager] aten::lt.Scalar"""
        op_fn = _cpu_op("lt")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_lt_Tensor(self):
        """[cpu_eager] aten::lt.Tensor"""
        op_fn = _cpu_op("lt")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_masked_select(self):
        """[cpu_eager] aten::masked_select"""
        op_fn = _cpu_op("masked_select")
        # 创建输入
        t_self = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        mask = torch.randint(0, 2, [10, 10], device="cpu").bool()

        # 前向
        out = op_fn(t_self, mask)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mask.grad is not None:
                self.assertFalse(mask.grad.isnan().all(), "mask.grad is all NaN")

    def test_cpu_aten_max(self):
        """[cpu_eager] aten::max"""
        op_fn = _cpu_op("max")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_max_dim(self):
        """[cpu_eager] aten::max.dim"""
        op_fn = _cpu_op("max")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_max_dim_max(self):
        """[cpu_eager] aten::max.dim_max"""
        op_fn = _cpu_op("max")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_max_unpool2d(self):
        """[cpu_eager] aten::max_unpool2d"""
        op_fn = _cpu_op("max_unpool2d")
        # 创建输入
        t_self = torch.randn([1, 2, 1, 3], dtype=torch.float32, device="cpu", requires_grad=True)
        indices = torch.randint(0, 10, [1, 2, 1, 3], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, indices, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if indices.grad is not None:
                self.assertFalse(indices.grad.isnan().all(), "indices.grad is all NaN")

    def test_cpu_aten_max_unpool3d(self):
        """[cpu_eager] aten::max_unpool3d"""
        op_fn = _cpu_op("max_unpool3d")
        # 创建输入
        t_self = torch.randn([1, 2, 1, 3, 2], dtype=torch.float32, device="cpu", requires_grad=True)
        indices = torch.randint(0, 10, [1, 2, 1, 3, 2], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, indices, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6, 5])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if indices.grad is not None:
                self.assertFalse(indices.grad.isnan().all(), "indices.grad is all NaN")

    def test_cpu_aten_max_pool2d_with_indices(self):
        """[cpu_eager] aten::max_pool2d_with_indices"""
        op_fn = _cpu_op("max_pool2d_with_indices")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2, [], 0, 1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_max_pool3d_with_indices(self):
        """[cpu_eager] aten::max_pool3d_with_indices"""
        op_fn = _cpu_op("max_pool3d_with_indices")
        # 创建输入
        t_self = torch.randn([1, 2, 4, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 3, [], 0, 1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_maximum(self):
        """[cpu_eager] aten::maximum"""
        op_fn = _cpu_op("maximum")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_mean(self):
        """[cpu_eager] aten::mean"""
        op_fn = _cpu_op("mean")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_mean_dim(self):
        """[cpu_eager] aten::mean.dim"""
        op_fn = _cpu_op("mean")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [0] * 1, False, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_median(self):
        """[cpu_eager] aten::median"""
        op_fn = _cpu_op("median")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_median_dim(self):
        """[cpu_eager] aten::median.dim"""
        op_fn = _cpu_op("median")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_median_dim_values(self):
        """[cpu_eager] aten::median.dim_values"""
        op_fn = _cpu_op("median")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_min(self):
        """[cpu_eager] aten::min"""
        op_fn = _cpu_op("min")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_min_dim(self):
        """[cpu_eager] aten::min.dim"""
        op_fn = _cpu_op("min")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_min_dim_min(self):
        """[cpu_eager] aten::min.dim_min"""
        op_fn = _cpu_op("min")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_minimum(self):
        """[cpu_eager] aten::minimum"""
        op_fn = _cpu_op("minimum")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_mish(self):
        """[cpu_eager] aten::mish"""
        op_fn = _cpu_op("mish")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_mm(self):
        """[cpu_eager] aten::mm"""
        op_fn = _cpu_op("mm")
        # 创建输入
        t_self = torch.randn([5, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        mat2 = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, mat2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mat2.grad is not None:
                self.assertFalse(mat2.grad.isnan().all(), "mat2.grad is all NaN")

    def test_cpu_aten_mse_loss(self):
        """[cpu_eager] aten::mse_loss"""
        op_fn = _cpu_op("mse_loss")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, target, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten_mul_Scalar(self):
        """[cpu_eager] aten::mul.Scalar"""
        op_fn = _cpu_op("mul")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_mul_Tensor(self):
        """[cpu_eager] aten::mul.Tensor"""
        op_fn = _cpu_op("mul")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_mv(self):
        """[cpu_eager] aten::mv"""
        op_fn = _cpu_op("mv")
        # 创建输入
        t_self = torch.randn([5, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        vec = torch.randn([10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, vec)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if vec.grad is not None:
                self.assertFalse(vec.grad.isnan().all(), "vec.grad is all NaN")

    def test_cpu_aten_nan_to_num(self):
        """[cpu_eager] aten::nan_to_num"""
        op_fn = _cpu_op("nan_to_num")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, None, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_nanmedian(self):
        """[cpu_eager] aten::nanmedian"""
        op_fn = _cpu_op("nanmedian")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_nanmedian_dim(self):
        """[cpu_eager] aten::nanmedian.dim"""
        op_fn = _cpu_op("nanmedian")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_nansum(self):
        """[cpu_eager] aten::nansum"""
        op_fn = _cpu_op("nansum")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [0] * 1, False, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_native_batch_norm(self):
        """[cpu_eager] aten::native_batch_norm"""
        op_fn = _cpu_op("native_batch_norm")
        # 创建输入
        t_input = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, training=True, weight=None, bias=None, running_mean=None, running_var=None, momentum=0.5, eps=0.6)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")

    def test_cpu_aten_native_dropout(self):
        """[cpu_eager] aten::native_dropout"""
        op_fn = _cpu_op("native_dropout")
        # 创建输入
        t_input = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, p=0.5, train=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")

    def test_cpu_aten_native_group_norm(self):
        """[cpu_eager] aten::native_group_norm"""
        op_fn = _cpu_op("native_group_norm")
        # 创建输入
        t_input = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_input, N=4, C=16, HxW=1, group=4, eps=1e-05, weight=None, bias=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_native_layer_norm(self):
        """[cpu_eager] aten::native_layer_norm"""
        op_fn = _cpu_op("native_layer_norm")
        # 创建输入
        t_input = torch.randn([1, 2, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, [1, 2, 3], None, None, 0.5)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")

    def test_cpu_aten_ne_Scalar(self):
        """[cpu_eager] aten::ne.Scalar"""
        op_fn = _cpu_op("ne")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_ne_Tensor(self):
        """[cpu_eager] aten::ne.Tensor"""
        op_fn = _cpu_op("ne")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu")
        other = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_neg(self):
        """[cpu_eager] aten::neg"""
        op_fn = _cpu_op("neg")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_nonzero(self):
        """[cpu_eager] aten::nonzero"""
        op_fn = _cpu_op("nonzero")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, as_tuple=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_norm_ScalarOpt_dtype(self):
        """[cpu_eager] aten::norm.ScalarOpt_dtype"""
        op_fn = _cpu_op("norm")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_normal_Tensor_float(self):
        """[cpu_eager] aten::normal.Tensor_float"""
        op_fn = _cpu_op("normal")
        # 创建输入
        mean = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(mean, 1, generator=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if mean.grad is not None:
                self.assertFalse(mean.grad.isnan().all(), "mean.grad is all NaN")

    def test_cpu_aten_one_hot(self):
        """[cpu_eager] aten::one_hot"""
        op_fn = _cpu_op("one_hot")
        # 创建输入
        t_self = torch.randint(0, 10, [4], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, num_classes=10)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_pdist(self):
        """[cpu_eager] aten::pdist"""
        op_fn = _cpu_op("pdist")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_pow_Scalar(self):
        """[cpu_eager] aten::pow.Scalar"""
        op_fn = _cpu_op("pow")
        # 创建输入
        exponent = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(1, exponent)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if exponent.grad is not None:
                self.assertFalse(exponent.grad.isnan().all(), "exponent.grad is all NaN")

    def test_cpu_aten_pow_Tensor_Scalar(self):
        """[cpu_eager] aten::pow.Tensor_Scalar"""
        op_fn = _cpu_op("pow")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_pow_Tensor_Tensor(self):
        """[cpu_eager] aten::pow.Tensor_Tensor"""
        op_fn = _cpu_op("pow")
        # 创建输入
        t_self = torch.rand([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        exponent = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, exponent)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if exponent.grad is not None:
                self.assertFalse(exponent.grad.isnan().all(), "exponent.grad is all NaN")

    def test_cpu_aten_polar(self):
        """[cpu_eager] aten::polar"""
        op_fn = _cpu_op("polar")
        # 创建输入
        abs = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        angle = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(abs, angle)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if abs.grad is not None:
                self.assertFalse(abs.grad.isnan().all(), "abs.grad is all NaN")
            if angle.grad is not None:
                self.assertFalse(angle.grad.isnan().all(), "angle.grad is all NaN")

    def test_cpu_aten_prod(self):
        """[cpu_eager] aten::prod"""
        op_fn = _cpu_op("prod")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_prod_dim_int(self):
        """[cpu_eager] aten::prod.dim_int"""
        op_fn = _cpu_op("prod")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, False, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_reciprocal(self):
        """[cpu_eager] aten::reciprocal"""
        op_fn = _cpu_op("reciprocal")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_reflection_pad1d(self):
        """[cpu_eager] aten::reflection_pad1d"""
        op_fn = _cpu_op("reflection_pad1d")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_reflection_pad2d(self):
        """[cpu_eager] aten::reflection_pad2d"""
        op_fn = _cpu_op("reflection_pad2d")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 4)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_reflection_pad3d(self):
        """[cpu_eager] aten::reflection_pad3d"""
        op_fn = _cpu_op("reflection_pad3d")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 6)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_relu(self):
        """[cpu_eager] aten::relu"""
        op_fn = _cpu_op("relu")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_remainder_Scalar(self):
        """[cpu_eager] aten::remainder.Scalar"""
        op_fn = _cpu_op("remainder")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_remainder_Scalar_Tensor(self):
        """[cpu_eager] aten::remainder.Scalar_Tensor"""
        op_fn = _cpu_op("remainder")
        # 创建输入
        other = torch.randn([5, 1], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_remainder_Tensor(self):
        """[cpu_eager] aten::remainder.Tensor"""
        op_fn = _cpu_op("remainder")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_renorm(self):
        """[cpu_eager] aten::renorm"""
        op_fn = _cpu_op("renorm")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, 1, 0.5)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_replication_pad1d(self):
        """[cpu_eager] aten::replication_pad1d"""
        op_fn = _cpu_op("replication_pad1d")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_replication_pad2d(self):
        """[cpu_eager] aten::replication_pad2d"""
        op_fn = _cpu_op("replication_pad2d")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 4)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_replication_pad3d(self):
        """[cpu_eager] aten::replication_pad3d"""
        op_fn = _cpu_op("replication_pad3d")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 6)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_roll(self):
        """[cpu_eager] aten::roll"""
        op_fn = _cpu_op("roll")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_round(self):
        """[cpu_eager] aten::round"""
        op_fn = _cpu_op("round")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, decimals=-3)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_round_decimals(self):
        """[cpu_eager] aten::round.decimals"""
        op_fn = _cpu_op("round")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, decimals=0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_rrelu_with_noise(self):
        """[cpu_eager] aten::rrelu_with_noise"""
        op_fn = _cpu_op("rrelu_with_noise")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        noise = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, noise, 0.125, 0.3333333333333333, False, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_rsqrt(self):
        """[cpu_eager] aten::rsqrt"""
        op_fn = _cpu_op("rsqrt")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_rsub_Scalar(self):
        """[cpu_eager] aten::rsub.Scalar"""
        op_fn = _cpu_op("rsub")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_rsub_Tensor(self):
        """[cpu_eager] aten::rsub.Tensor"""
        op_fn = _cpu_op("rsub")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_scaled_dot_product_attention(self):
        """[cpu_eager] aten::scaled_dot_product_attention"""
        op_fn = _cpu_op("scaled_dot_product_attention")
        # 创建输入
        query = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        key = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        value = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(query, key, value, None, 0.0, False, scale=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_scaled_dot_product_attention(self):
        """[cpu_eager] aten::scaled_dot_product_attention"""
        op_fn = _cpu_op("scaled_dot_product_attention")
        # 创建输入
        query = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        key = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        value = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(query, key, value, None, 0.0, False, scale=None, enable_gqa=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_scatter_add(self):
        """[cpu_eager] aten::scatter_add"""
        op_fn = _cpu_op("scatter_add")
        # 创建输入
        t_self = torch.randn([10, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [5, 5], dtype=torch.int64, device="cpu")
        src = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, index, src)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")
            if src.grad is not None:
                self.assertFalse(src.grad.isnan().all(), "src.grad is all NaN")

    def test_cpu_aten_searchsorted_Scalar(self):
        """[cpu_eager] aten::searchsorted.Scalar"""
        op_fn = _cpu_op("searchsorted")
        # 创建输入
        sorted_sequence = torch.randn([10], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(sorted_sequence, 1, out_int32=False, right=False, side=None, sorter=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_searchsorted_Tensor(self):
        """[cpu_eager] aten::searchsorted.Tensor"""
        op_fn = _cpu_op("searchsorted")
        # 创建输入
        sorted_sequence = torch.randn([10], dtype=torch.float32, device="cpu")
        t_self = torch.randn([10], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(sorted_sequence, t_self, out_int32=False, right=False, side=None, sorter=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_sgn(self):
        """[cpu_eager] aten::sgn"""
        op_fn = _cpu_op("sgn")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sigmoid(self):
        """[cpu_eager] aten::sigmoid"""
        op_fn = _cpu_op("sigmoid")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sign(self):
        """[cpu_eager] aten::sign"""
        op_fn = _cpu_op("sign")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_silu(self):
        """[cpu_eager] aten::silu"""
        op_fn = _cpu_op("silu")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sin(self):
        """[cpu_eager] aten::sin"""
        op_fn = _cpu_op("sin")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sinc(self):
        """[cpu_eager] aten::sinc"""
        op_fn = _cpu_op("sinc")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sinh(self):
        """[cpu_eager] aten::sinh"""
        op_fn = _cpu_op("sinh")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_slogdet(self):
        """[cpu_eager] aten::slogdet"""
        op_fn = _cpu_op("slogdet")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_smooth_l1_loss(self):
        """[cpu_eager] aten::smooth_l1_loss"""
        op_fn = _cpu_op("smooth_l1_loss")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, target, 1, 1.0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten_soft_margin_loss(self):
        """[cpu_eager] aten::soft_margin_loss"""
        op_fn = _cpu_op("soft_margin_loss")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        target = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, target, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_softplus(self):
        """[cpu_eager] aten::softplus"""
        op_fn = _cpu_op("softplus")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, 20)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_softshrink(self):
        """[cpu_eager] aten::softshrink"""
        op_fn = _cpu_op("softshrink")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, lambd=0.0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sort(self):
        """[cpu_eager] aten::sort"""
        op_fn = _cpu_op("sort")
        # 创建输入
        t_self = torch.randn([8000], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, -1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sort_stable(self):
        """[cpu_eager] aten::sort.stable"""
        op_fn = _cpu_op("sort")
        # 创建输入
        t_self = torch.randn([8000], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, dim=-1, descending=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sort_values(self):
        """[cpu_eager] aten::sort.values"""
        op_fn = _cpu_op("sort")
        # 创建输入
        t_self = torch.randn([8000], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, -1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sort_values_stable(self):
        """[cpu_eager] aten::sort.values_stable"""
        op_fn = _cpu_op("sort")
        # 创建输入
        t_self = torch.randn([8000], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, dim=-1, descending=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sqrt(self):
        """[cpu_eager] aten::sqrt"""
        op_fn = _cpu_op("sqrt")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_stack(self):
        """[cpu_eager] aten::stack"""
        op_fn = _cpu_op("stack")
        # 创建输入
        tensors = [torch.randn([3, 4], dtype=torch.float32, device="cpu", requires_grad=True)]

        # 前向
        out = op_fn(tensors, -1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性

    def test_cpu_aten_std_correction(self):
        """[cpu_eager] aten::std.correction"""
        op_fn = _cpu_op("std")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, None, correction=None, keepdim=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_std_mean_correction(self):
        """[cpu_eager] aten::std_mean.correction"""
        op_fn = _cpu_op("std_mean")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, None, correction=None, keepdim=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_stft(self):
        """[cpu_eager] aten::stft"""
        op_fn = _cpu_op("stft")
        # 创建输入
        t_self = torch.randn([100], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_stft(self):
        """[cpu_eager] aten::stft"""
        op_fn = _cpu_op("stft")
        # 创建输入
        t_self = torch.randn([100], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None, align_to_window=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sub_Scalar(self):
        """[cpu_eager] aten::sub.Scalar"""
        op_fn = _cpu_op("sub")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sub_Tensor(self):
        """[cpu_eager] aten::sub.Tensor"""
        op_fn = _cpu_op("sub")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other, alpha=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_sum(self):
        """[cpu_eager] aten::sum"""
        op_fn = _cpu_op("sum")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_sum_dim_IntList(self):
        """[cpu_eager] aten::sum.dim_IntList"""
        op_fn = _cpu_op("sum")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [0] * 1, False, dtype=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_take(self):
        """[cpu_eager] aten::take"""
        op_fn = _cpu_op("take")
        # 创建输入
        t_self = torch.randn([3, 3], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [3], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, index)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")

    def test_cpu_aten_tan(self):
        """[cpu_eager] aten::tan"""
        op_fn = _cpu_op("tan")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_tanh(self):
        """[cpu_eager] aten::tanh"""
        op_fn = _cpu_op("tanh")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_threshold(self):
        """[cpu_eager] aten::threshold"""
        op_fn = _cpu_op("threshold")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_topk(self):
        """[cpu_eager] aten::topk"""
        op_fn = _cpu_op("topk")
        # 创建输入
        t_self = torch.randn([5, 10, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 3, -1, True, True)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_topk_values(self):
        """[cpu_eager] aten::topk.values"""
        op_fn = _cpu_op("topk")
        # 创建输入
        t_self = torch.randn([5, 10, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 3, -1, True, True)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_trace(self):
        """[cpu_eager] aten::trace"""
        op_fn = _cpu_op("trace")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_triangular_solve_X(self):
        """[cpu_eager] aten::triangular_solve.X"""
        op_fn = _cpu_op("triangular_solve")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        A = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, A, True, False, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if A.grad is not None:
                self.assertFalse(A.grad.isnan().all(), "A.grad is all NaN")

    def test_cpu_aten_tril(self):
        """[cpu_eager] aten::tril"""
        op_fn = _cpu_op("tril")
        # 创建输入
        t_self = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_triu(self):
        """[cpu_eager] aten::triu"""
        op_fn = _cpu_op("triu")
        # 创建输入
        t_self = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_trunc(self):
        """[cpu_eager] aten::trunc"""
        op_fn = _cpu_op("trunc")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_unique_consecutive(self):
        """[cpu_eager] aten::unique_consecutive"""
        op_fn = _cpu_op("unique_consecutive")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, dim=None, return_counts=False, return_inverse=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_unique_dim(self):
        """[cpu_eager] aten::unique_dim"""
        op_fn = _cpu_op("unique_dim")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 0, True, False, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_upsample_bicubic2d(self):
        """[cpu_eager] aten::upsample_bicubic2d"""
        op_fn = _cpu_op("upsample_bicubic2d")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2, False, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__upsample_bicubic2d_aa(self):
        """[cpu_eager] aten::_upsample_bicubic2d_aa"""
        op_fn = _cpu_op("_upsample_bicubic2d_aa")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2, False, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_upsample_bilinear2d(self):
        """[cpu_eager] aten::upsample_bilinear2d"""
        op_fn = _cpu_op("upsample_bilinear2d")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2, False, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_upsample_linear1d(self):
        """[cpu_eager] aten::upsample_linear1d"""
        op_fn = _cpu_op("upsample_linear1d")
        # 创建输入
        t_self = torch.randn([1, 2, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 1, False, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_upsample_nearest1d(self):
        """[cpu_eager] aten::upsample_nearest1d"""
        op_fn = _cpu_op("upsample_nearest1d")
        # 创建输入
        t_self = torch.randn([1, 2, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 1, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_upsample_nearest2d(self):
        """[cpu_eager] aten::upsample_nearest2d"""
        op_fn = _cpu_op("upsample_nearest2d")
        # 创建输入
        t_self = torch.randn([1, 2, 8, 8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 2, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_upsample_nearest3d(self):
        """[cpu_eager] aten::upsample_nearest3d"""
        op_fn = _cpu_op("upsample_nearest3d")
        # 创建输入
        t_self = torch.randn([1, 2, 4, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 3, None, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__upsample_nearest_exact3d(self):
        """[cpu_eager] aten::_upsample_nearest_exact3d"""
        op_fn = _cpu_op("_upsample_nearest_exact3d")
        # 创建输入
        t_self = torch.randn([1, 2, 4, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 3, None, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_upsample_trilinear3d(self):
        """[cpu_eager] aten::upsample_trilinear3d"""
        op_fn = _cpu_op("upsample_trilinear3d")
        # 创建输入
        t_self = torch.randn([1, 2, 4, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [4] * 3, False, None, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_var_correction(self):
        """[cpu_eager] aten::var.correction"""
        op_fn = _cpu_op("var")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, None, correction=None, keepdim=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_var_mean_correction(self):
        """[cpu_eager] aten::var_mean.correction"""
        op_fn = _cpu_op("var_mean")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, None, correction=None, keepdim=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_vdot(self):
        """[cpu_eager] aten::vdot"""
        op_fn = _cpu_op("vdot")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_view_as_complex(self):
        """[cpu_eager] aten::view_as_complex"""
        op_fn = _cpu_op("view_as_complex")
        # 创建输入
        t_self = torch.randn([5, 2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_where(self):
        """[cpu_eager] aten::where"""
        op_fn = _cpu_op("where")
        # 创建输入
        condition = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(condition)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if condition.grad is not None:
                self.assertFalse(condition.grad.isnan().all(), "condition.grad is all NaN")

    def test_cpu_aten_where_self(self):
        """[cpu_eager] aten::where.self"""
        op_fn = _cpu_op("where")
        # 创建输入
        condition = torch.randint(0, 2, [10, 10], device="cpu").bool()
        t_self = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([10, 10], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(condition, t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if condition.grad is not None:
                self.assertFalse(condition.grad.isnan().all(), "condition.grad is all NaN")
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_xlogy_OutScalar_Other(self):
        """[cpu_eager] aten::xlogy.OutScalar_Other"""
        op_fn = _cpu_op("xlogy")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_xlogy_OutScalar_Self(self):
        """[cpu_eager] aten::xlogy.OutScalar_Self"""
        op_fn = _cpu_op("xlogy")
        # 创建输入
        other = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(1, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_xlogy_OutTensor(self):
        """[cpu_eager] aten::xlogy.OutTensor"""
        op_fn = _cpu_op("xlogy")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.rand([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_xlogy_Scalar_Other(self):
        """[cpu_eager] aten::xlogy.Scalar_Other"""
        op_fn = _cpu_op("xlogy")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_xlogy_Scalar_Self(self):
        """[cpu_eager] aten::xlogy.Scalar_Self"""
        op_fn = _cpu_op("xlogy")
        # 创建输入
        other = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(1, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_xlogy_Tensor(self):
        """[cpu_eager] aten::xlogy.Tensor"""
        op_fn = _cpu_op("xlogy")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.rand([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_isin_Tensor_Tensor(self):
        """[cpu_eager] aten::isin.Tensor_Tensor"""
        op_fn = _cpu_op("isin")
        # 创建输入
        elements = torch.randn([20], dtype=torch.float32, device="cpu")
        test_elements = torch.randn([5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(elements, test_elements, assume_unique=False, invert=False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_logit(self):
        """[cpu_eager] aten::logit"""
        op_fn = _cpu_op("logit")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_copysign_Scalar(self):
        """[cpu_eager] aten::copysign.Scalar"""
        op_fn = _cpu_op("copysign")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__lazy_clone(self):
        """[cpu_eager] aten::_lazy_clone"""
        op_fn = _cpu_op("_lazy_clone")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_broadcast_to(self):
        """[cpu_eager] aten::broadcast_to"""
        op_fn = _cpu_op("broadcast_to")
        # 创建输入
        t_self = torch.randn([5, 1, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [5, 5, 5])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_chunk(self):
        """[cpu_eager] aten::chunk"""
        op_fn = _cpu_op("chunk")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_tensor_split_sections(self):
        """[cpu_eager] aten::tensor_split.sections"""
        op_fn = _cpu_op("tensor_split")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_tensor_split_indices(self):
        """[cpu_eager] aten::tensor_split.indices"""
        op_fn = _cpu_op("tensor_split")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [0], 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_conv1d(self):
        """[cpu_eager] aten::conv1d"""
        op_fn = _cpu_op("conv1d")
        # 创建输入
        t_input = torch.randn([1, 3, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([3, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, stride=[2], padding=2, groups=1, bias=None, dilation=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv2d(self):
        """[cpu_eager] aten::conv2d"""
        op_fn = _cpu_op("conv2d")
        # 创建输入
        t_input = torch.randn([1, 3, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([3, 3, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv3d(self):
        """[cpu_eager] aten::conv3d"""
        op_fn = _cpu_op("conv3d")
        # 创建输入
        t_input = torch.randn([1, 1, 4, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([1, 1, 1, 1, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, padding='same', bias=None, stride=1, dilation=1, groups=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv1d_padding(self):
        """[cpu_eager] aten::conv1d.padding"""
        op_fn = _cpu_op("conv1d")
        # 创建输入
        t_input = torch.randn([1, 3, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([3, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, stride=[2], padding=2, groups=1, bias=None, dilation=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv2d_padding(self):
        """[cpu_eager] aten::conv2d.padding"""
        op_fn = _cpu_op("conv2d")
        # 创建输入
        t_input = torch.randn([1, 3, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([3, 3, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv3d_padding(self):
        """[cpu_eager] aten::conv3d.padding"""
        op_fn = _cpu_op("conv3d")
        # 创建输入
        t_input = torch.randn([1, 1, 4, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([1, 1, 1, 1, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, padding='same', bias=None, stride=1, dilation=1, groups=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv_transpose1d(self):
        """[cpu_eager] aten::conv_transpose1d"""
        op_fn = _cpu_op("conv_transpose1d")
        # 创建输入
        t_input = torch.randn([1, 3, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([3, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, stride=[2], padding=2, output_padding=[1], groups=1, bias=None, dilation=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv_transpose2d_input(self):
        """[cpu_eager] aten::conv_transpose2d.input"""
        op_fn = _cpu_op("conv_transpose2d")
        # 创建输入
        t_input = torch.randn([1, 3, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([3, 3, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, stride=[2, 2], padding=2, output_padding=[1, 1], groups=1, bias=None, dilation=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_conv_transpose3d_input(self):
        """[cpu_eager] aten::conv_transpose3d.input"""
        op_fn = _cpu_op("conv_transpose3d")
        # 创建输入
        t_input = torch.randn([1, 3, 4, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([3, 3, 3, 3, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, stride=[2, 2, 2], padding=2, output_padding=[1, 1, 1], groups=1, bias=None, dilation=1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_cummax(self):
        """[cpu_eager] aten::cummax"""
        op_fn = _cpu_op("cummax")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_cummin(self):
        """[cpu_eager] aten::cummin"""
        op_fn = _cpu_op("cummin")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_diagonal(self):
        """[cpu_eager] aten::diagonal"""
        op_fn = _cpu_op("diagonal")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, 0, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_unflatten_int(self):
        """[cpu_eager] aten::unflatten.int"""
        op_fn = _cpu_op("unflatten")
        # 创建输入
        t_self = torch.randn([8], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, [8])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fill_Scalar(self):
        """[cpu_eager] aten::fill.Scalar"""
        op_fn = _cpu_op("fill")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, value=True)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fill_Tensor(self):
        """[cpu_eager] aten::fill.Tensor"""
        op_fn = _cpu_op("fill")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)
        value = torch.randn([], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, value)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if value.grad is not None:
                self.assertFalse(value.grad.isnan().all(), "value.grad is all NaN")

    def test_cpu_aten_layer_norm(self):
        """[cpu_eager] aten::layer_norm"""
        op_fn = _cpu_op("layer_norm")
        # 创建输入
        t_input = torch.randn([1, 2, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, eps=0.5, normalized_shape=[1, 2, 3], weight=None, bias=None, cudnn_enable=True)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")

    def test_cpu_aten_linear(self):
        """[cpu_eager] aten::linear"""
        op_fn = _cpu_op("linear")
        # 创建输入
        t_input = torch.randn([3], dtype=torch.float32, device="cpu", requires_grad=True)
        weight = torch.randn([4, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_input, weight, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_input.grad is not None:
                self.assertFalse(t_input.grad.isnan().all(), "t_input.grad is all NaN")
            if weight.grad is not None:
                self.assertFalse(weight.grad.isnan().all(), "weight.grad is all NaN")

    def test_cpu_aten_logcumsumexp(self):
        """[cpu_eager] aten::logcumsumexp"""
        op_fn = _cpu_op("logcumsumexp")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_matmul(self):
        """[cpu_eager] aten::matmul"""
        op_fn = _cpu_op("matmul")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_mode_values(self):
        """[cpu_eager] aten::mode.values"""
        op_fn = _cpu_op("mode")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, -1, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_mvlgamma(self):
        """[cpu_eager] aten::mvlgamma"""
        op_fn = _cpu_op("mvlgamma")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_narrow(self):
        """[cpu_eager] aten::narrow"""
        op_fn = _cpu_op("narrow")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, 2, 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_narrow_Tensor(self):
        """[cpu_eager] aten::narrow.Tensor"""
        op_fn = _cpu_op("narrow")
        # 创建输入
        t_self = torch.randn([20, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        start = torch.randint(0, 10, [], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, 0, start, 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if start.grad is not None:
                self.assertFalse(start.grad.isnan().all(), "start.grad is all NaN")

    def test_cpu_aten__native_batch_norm_legit_no_training(self):
        """[cpu_eager] aten::_native_batch_norm_legit_no_training"""
        op_fn = _cpu_op("_native_batch_norm_legit_no_training")
        # 创建输入
        t_input = torch.randn([4, 16], dtype=torch.float32, device="cpu")
        running_mean = torch.randn([16], dtype=torch.float32, device="cpu")
        running_var = torch.randn([16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_input, None, None, running_mean, running_var, 0.0, 0.0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__euclidean_dist(self):
        """[cpu_eager] aten::_euclidean_dist"""
        op_fn = _cpu_op("_euclidean_dist")
        # 创建输入
        x1 = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        x2 = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(x1, x2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if x1.grad is not None:
                self.assertFalse(x1.grad.isnan().all(), "x1.grad is all NaN")
            if x2.grad is not None:
                self.assertFalse(x2.grad.isnan().all(), "x2.grad is all NaN")

    def test_cpu_aten_permute(self):
        """[cpu_eager] aten::permute"""
        op_fn = _cpu_op("permute")
        # 创建输入
        t_self = torch.randn([1, 2, 3, 4], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [0, 2, 3, 1])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_native_channel_shuffle(self):
        """[cpu_eager] aten::native_channel_shuffle"""
        op_fn = _cpu_op("native_channel_shuffle")
        # 创建输入
        t_self = torch.randn([1, 4, 4, 4], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 4)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_rad2deg(self):
        """[cpu_eager] aten::rad2deg"""
        op_fn = _cpu_op("rad2deg")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_deg2rad(self):
        """[cpu_eager] aten::deg2rad"""
        op_fn = _cpu_op("deg2rad")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_rand_like(self):
        """[cpu_eager] aten::rand_like"""
        op_fn = _cpu_op("rand_like")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_rand_like_generator(self):
        """[cpu_eager] aten::rand_like.generator"""
        op_fn = _cpu_op("rand_like")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_randint_like(self):
        """[cpu_eager] aten::randint_like"""
        op_fn = _cpu_op("randint_like")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_randint_like_generator(self):
        """[cpu_eager] aten::randint_like.generator"""
        op_fn = _cpu_op("randint_like")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_randn_like(self):
        """[cpu_eager] aten::randn_like"""
        op_fn = _cpu_op("randn_like")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_randn_like_generator(self):
        """[cpu_eager] aten::randn_like.generator"""
        op_fn = _cpu_op("randn_like")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_reshape(self):
        """[cpu_eager] aten::reshape"""
        op_fn = _cpu_op("reshape")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [25, 5])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_select_int(self):
        """[cpu_eager] aten::select.int"""
        op_fn = _cpu_op("select")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_slice_Tensor(self):
        """[cpu_eager] aten::slice.Tensor"""
        op_fn = _cpu_op("slice")
        # 创建输入
        t_self = torch.randn([3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, None, None, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_slice_inverse(self):
        """[cpu_eager] aten::slice_inverse"""
        op_fn = _cpu_op("slice_inverse")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        src = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, src, 0, None, None, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if src.grad is not None:
                self.assertFalse(src.grad.isnan().all(), "src.grad is all NaN")

    def test_cpu_aten_unsafe_split_Tensor(self):
        """[cpu_eager] aten::unsafe_split.Tensor"""
        op_fn = _cpu_op("unsafe_split")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 2, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_split_Tensor(self):
        """[cpu_eager] aten::split.Tensor"""
        op_fn = _cpu_op("split")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [1, 3, 1], 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_split_sizes(self):
        """[cpu_eager] aten::split.sizes"""
        op_fn = _cpu_op("split")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [1, 3, 1], 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_split_with_sizes(self):
        """[cpu_eager] aten::split_with_sizes"""
        op_fn = _cpu_op("split_with_sizes")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [1, 3, 1], 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_squeeze(self):
        """[cpu_eager] aten::squeeze"""
        op_fn = _cpu_op("squeeze")
        # 创建输入
        t_self = torch.randn([1, 1, 1, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_squeeze_dim(self):
        """[cpu_eager] aten::squeeze.dim"""
        op_fn = _cpu_op("squeeze")
        # 创建输入
        t_self = torch.randn([1, 1, 1, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_squeeze_dims(self):
        """[cpu_eager] aten::squeeze.dims"""
        op_fn = _cpu_op("squeeze")
        # 创建输入
        t_self = torch.randn([1, 1, 1, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__chunk_cat(self):
        """[cpu_eager] aten::_chunk_cat"""
        op_fn = _cpu_op("_chunk_cat")
        # 创建输入
        tensors = [torch.randn([1, 2, 3], dtype=torch.float32, device="cpu"), torch.randn([1, 2, 3], dtype=torch.float32, device="cpu")]

        # 前向
        out = op_fn(tensors, -1, 5)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__stack(self):
        """[cpu_eager] aten::_stack"""
        op_fn = _cpu_op("_stack")
        # 创建输入
        tensors = [torch.randn([4, 16], dtype=torch.float32, device="cpu"), torch.randn([4, 16], dtype=torch.float32, device="cpu")]

        # 前向
        out = op_fn(tensors, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_sum_to_size(self):
        """[cpu_eager] aten::sum_to_size"""
        op_fn = _cpu_op("sum_to_size")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [1])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_t(self):
        """[cpu_eager] aten::t"""
        op_fn = _cpu_op("t")
        # 创建输入
        t_self = torch.randn([1, 2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_tile(self):
        """[cpu_eager] aten::tile"""
        op_fn = _cpu_op("tile")
        # 创建输入
        t_self = torch.randn([2], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_transpose_int(self):
        """[cpu_eager] aten::transpose.int"""
        op_fn = _cpu_op("transpose")
        # 创建输入
        t_self = torch.randn([1, 2, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, -1, -2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_rot90(self):
        """[cpu_eager] aten::rot90"""
        op_fn = _cpu_op("rot90")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1, [0,1])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_unsqueeze(self):
        """[cpu_eager] aten::unsqueeze"""
        op_fn = _cpu_op("unsqueeze")
        # 创建输入
        t_self = torch.randn([3, 4, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_frexp_Tensor(self):
        """[cpu_eager] aten::frexp.Tensor"""
        op_fn = _cpu_op("frexp")
        # 创建输入
        t_self = torch.randn([20], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_clone(self):
        """[cpu_eager] aten::clone"""
        op_fn = _cpu_op("clone")
        # 创建输入
        t_self = torch.randn([5, 10, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__grouped_mm(self):
        """[cpu_eager] aten::_grouped_mm"""
        op_fn = _cpu_op("_grouped_mm")
        # 创建输入
        t_self = torch.randn([4, 16, 32], dtype=torch.float32, device="cpu", requires_grad=True)
        mat2 = torch.randn([4, 32, 64], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, mat2, None, None, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mat2.grad is not None:
                self.assertFalse(mat2.grad.isnan().all(), "mat2.grad is all NaN")

    def test_cpu_aten_unbind_int(self):
        """[cpu_eager] aten::unbind.int"""
        op_fn = _cpu_op("unbind")
        # 创建输入
        t_self = torch.randn([5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__to_copy(self):
        """[cpu_eager] aten::_to_copy"""
        op_fn = _cpu_op("_to_copy")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, non_blocking=False, memory_format=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_lift(self):
        """[cpu_eager] aten::lift"""
        op_fn = _cpu_op("lift")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_lift_fresh(self):
        """[cpu_eager] aten::lift_fresh"""
        op_fn = _cpu_op("lift_fresh")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_masked_fill_Scalar(self):
        """[cpu_eager] aten::masked_fill.Scalar"""
        op_fn = _cpu_op("masked_fill")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        mask = torch.randint(0, 2, [5, 5], device="cpu").bool()

        # 前向
        out = op_fn(t_self, mask, 10)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mask.grad is not None:
                self.assertFalse(mask.grad.isnan().all(), "mask.grad is all NaN")

    def test_cpu_aten_masked_fill_Tensor(self):
        """[cpu_eager] aten::masked_fill.Tensor"""
        op_fn = _cpu_op("masked_fill")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        mask = torch.randint(0, 2, [5, 5], device="cpu").bool()
        value = torch.randn([], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, mask, value)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mask.grad is not None:
                self.assertFalse(mask.grad.isnan().all(), "mask.grad is all NaN")
            if value.grad is not None:
                self.assertFalse(value.grad.isnan().all(), "value.grad is all NaN")

    def test_cpu_aten_masked_scatter(self):
        """[cpu_eager] aten::masked_scatter"""
        op_fn = _cpu_op("masked_scatter")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        mask = torch.randint(0, 2, [5, 5], device="cpu").bool()
        source = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, mask, source)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if mask.grad is not None:
                self.assertFalse(mask.grad.isnan().all(), "mask.grad is all NaN")
            if source.grad is not None:
                self.assertFalse(source.grad.isnan().all(), "source.grad is all NaN")

    def test_cpu_aten_put(self):
        """[cpu_eager] aten::put"""
        op_fn = _cpu_op("put")
        # 创建输入
        t_self = torch.randn([3, 3], dtype=torch.float32, device="cpu", requires_grad=True)
        index = torch.randint(0, 10, [3], dtype=torch.int64, device="cpu")
        source = torch.randn([3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, index, source, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if index.grad is not None:
                self.assertFalse(index.grad.isnan().all(), "index.grad is all NaN")
            if source.grad is not None:
                self.assertFalse(source.grad.isnan().all(), "source.grad is all NaN")

    def test_cpu_aten_bitwise_left_shift_Tensor_Scalar(self):
        """[cpu_eager] aten::bitwise_left_shift.Tensor_Scalar"""
        op_fn = _cpu_op("bitwise_left_shift")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_left_shift_Scalar_Tensor(self):
        """[cpu_eager] aten::bitwise_left_shift.Scalar_Tensor"""
        op_fn = _cpu_op("bitwise_left_shift")
        # 创建输入
        other = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(1, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_right_shift_Tensor_Scalar(self):
        """[cpu_eager] aten::bitwise_right_shift.Tensor_Scalar"""
        op_fn = _cpu_op("bitwise_right_shift")
        # 创建输入
        t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_bitwise_right_shift_Scalar_Tensor(self):
        """[cpu_eager] aten::bitwise_right_shift.Scalar_Tensor"""
        op_fn = _cpu_op("bitwise_right_shift")
        # 创建输入
        other = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="cpu")

        # 前向
        out = op_fn(1, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_cross_entropy_loss(self):
        """[cpu_eager] aten::cross_entropy_loss"""
        op_fn = _cpu_op("cross_entropy_loss")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, target, None, 1, -100, 0.0)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten_linalg_vander(self):
        """[cpu_eager] aten::linalg_vander"""
        op_fn = _cpu_op("linalg_vander")
        # 创建输入
        x = torch.randn([3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(x, N=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if x.grad is not None:
                self.assertFalse(x.grad.isnan().all(), "x.grad is all NaN")

    def test_cpu_aten_cholesky_solve(self):
        """[cpu_eager] aten::cholesky_solve"""
        op_fn = _cpu_op("cholesky_solve")
        # 创建输入
        t_self = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        input2 = torch.randn([5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, input2, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if input2.grad is not None:
                self.assertFalse(input2.grad.isnan().all(), "input2.grad is all NaN")

    def test_cpu_aten_dist(self):
        """[cpu_eager] aten::dist"""
        op_fn = _cpu_op("dist")
        # 创建输入
        t_self = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)
        other = torch.randn([5, 5, 5], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, other, 2)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_normal_functional(self):
        """[cpu_eager] aten::normal_functional"""
        op_fn = _cpu_op("normal_functional")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 0, 1, generator=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_alias(self):
        """[cpu_eager] aten::alias"""
        op_fn = _cpu_op("alias")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_nll_loss_nd(self):
        """[cpu_eager] aten::nll_loss_nd"""
        op_fn = _cpu_op("nll_loss_nd")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randint(0, 10, [4], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, target, None, 1, -100)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten_nll_loss(self):
        """[cpu_eager] aten::nll_loss"""
        op_fn = _cpu_op("nll_loss")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randint(0, 10, [4], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, target, None, 1, -100)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten_nll_loss2d(self):
        """[cpu_eager] aten::nll_loss2d"""
        op_fn = _cpu_op("nll_loss2d")
        # 创建输入
        t_self = torch.randn([4, 16, 4, 4], dtype=torch.float32, device="cpu", requires_grad=True)
        target = torch.randint(0, 10, [4, 4, 4], dtype=torch.int64, device="cpu")

        # 前向
        out = op_fn(t_self, target, None, 1, -100)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if target.grad is not None:
                self.assertFalse(target.grad.isnan().all(), "target.grad is all NaN")

    def test_cpu_aten__pad_circular(self):
        """[cpu_eager] aten::_pad_circular"""
        op_fn = _cpu_op("_pad_circular")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, [0])

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_isinf(self):
        """[cpu_eager] aten::isinf"""
        op_fn = _cpu_op("isinf")
        # 创建输入
        t_self = torch.randn([20, 20], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_xlog1py_self_scalar(self):
        """[cpu_eager] aten::special_xlog1py.self_scalar"""
        op_fn = _cpu_op("special_xlog1py")
        # 创建输入
        other = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(1, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_special_xlog1py_other_scalar(self):
        """[cpu_eager] aten::special_xlog1py.other_scalar"""
        op_fn = _cpu_op("special_xlog1py")
        # 创建输入
        t_self = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_special_zeta_self_scalar(self):
        """[cpu_eager] aten::special_zeta.self_scalar"""
        op_fn = _cpu_op("special_zeta")
        # 创建输入
        other = torch.randn([5, 1], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(1, other)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if other.grad is not None:
                self.assertFalse(other.grad.isnan().all(), "other.grad is all NaN")

    def test_cpu_aten_fft_fft(self):
        """[cpu_eager] aten::fft_fft"""
        op_fn = _cpu_op("fft_fft")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n=10, dim=1, norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_ifft(self):
        """[cpu_eager] aten::fft_ifft"""
        op_fn = _cpu_op("fft_ifft")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n=10, dim=1, norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_rfft(self):
        """[cpu_eager] aten::fft_rfft"""
        op_fn = _cpu_op("fft_rfft")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n=10, dim=1, norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_irfft(self):
        """[cpu_eager] aten::fft_irfft"""
        op_fn = _cpu_op("fft_irfft")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n=10, dim=1, norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_hfft(self):
        """[cpu_eager] aten::fft_hfft"""
        op_fn = _cpu_op("fft_hfft")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n=10, dim=1, norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_ihfft(self):
        """[cpu_eager] aten::fft_ihfft"""
        op_fn = _cpu_op("fft_ihfft")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, n=10, dim=1, norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_fft2(self):
        """[cpu_eager] aten::fft_fft2"""
        op_fn = _cpu_op("fft_fft2")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_ifft2(self):
        """[cpu_eager] aten::fft_ifft2"""
        op_fn = _cpu_op("fft_ifft2")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_rfft2(self):
        """[cpu_eager] aten::fft_rfft2"""
        op_fn = _cpu_op("fft_rfft2")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_irfft2(self):
        """[cpu_eager] aten::fft_irfft2"""
        op_fn = _cpu_op("fft_irfft2")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_hfft2(self):
        """[cpu_eager] aten::fft_hfft2"""
        op_fn = _cpu_op("fft_hfft2")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_ihfft2(self):
        """[cpu_eager] aten::fft_ihfft2"""
        op_fn = _cpu_op("fft_ihfft2")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_fftn(self):
        """[cpu_eager] aten::fft_fftn"""
        op_fn = _cpu_op("fft_fftn")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_ifftn(self):
        """[cpu_eager] aten::fft_ifftn"""
        op_fn = _cpu_op("fft_ifftn")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_rfftn(self):
        """[cpu_eager] aten::fft_rfftn"""
        op_fn = _cpu_op("fft_rfftn")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_irfftn(self):
        """[cpu_eager] aten::fft_irfftn"""
        op_fn = _cpu_op("fft_irfftn")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_hfftn(self):
        """[cpu_eager] aten::fft_hfftn"""
        op_fn = _cpu_op("fft_hfftn")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_fft_ihfftn(self):
        """[cpu_eager] aten::fft_ihfftn"""
        op_fn = _cpu_op("fft_ihfftn")
        # 创建输入
        t_self = torch.randn([5, 6, 7], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_linalg_lstsq(self):
        """[cpu_eager] aten::linalg_lstsq"""
        op_fn = _cpu_op("linalg_lstsq")
        # 创建输入
        t_self = torch.randn([2, 3], dtype=torch.float32, device="cpu", requires_grad=True)
        b = torch.randn([2, 3], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, b, None, driver=None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")
            if b.grad is not None:
                self.assertFalse(b.grad.isnan().all(), "b.grad is all NaN")

    def test_cpu_aten__test_parallel_materialize(self):
        """[cpu_eager] aten::_test_parallel_materialize"""
        op_fn = _cpu_op("_test_parallel_materialize")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(t_self, 0, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten__test_warn_in_autograd(self):
        """[cpu_eager] aten::_test_warn_in_autograd"""
        op_fn = _cpu_op("_test_warn_in_autograd")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__test_autograd_multiple_dispatch_fullcoverage(self):
        """[cpu_eager] aten::_test_autograd_multiple_dispatch.fullcoverage"""
        op_fn = _cpu_op("_test_autograd_multiple_dispatch")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__test_autograd_multiple_dispatch_ntonly(self):
        """[cpu_eager] aten::_test_autograd_multiple_dispatch.ntonly"""
        op_fn = _cpu_op("_test_autograd_multiple_dispatch")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, False)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__test_autograd_multiple_dispatch_view(self):
        """[cpu_eager] aten::_test_autograd_multiple_dispatch_view"""
        op_fn = _cpu_op("_test_autograd_multiple_dispatch_view")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten__safe_softmax(self):
        """[cpu_eager] aten::_safe_softmax"""
        op_fn = _cpu_op("_safe_softmax")
        # 创建输入
        t_self = torch.randn([4, 16], dtype=torch.float32, device="cpu", requires_grad=True)

        # 前向
        out = op_fn(t_self, 0, None)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

        # 反向
        _out = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:
            grad_out = torch.ones_like(_out)
            _out.backward(grad_out)
            # 检查反向梯度合法性
            if t_self.grad is not None:
                self.assertFalse(t_self.grad.isnan().all(), "t_self.grad is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_t_x_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_t.x_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_t")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_t_n_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_t.n_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_t")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_u_x_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_u.x_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_u")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_u_n_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_u.n_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_u")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_v_x_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_v.x_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_v")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_v_n_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_v.n_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_v")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_w_x_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_w.x_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_w")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_chebyshev_polynomial_w_n_scalar(self):
        """[cpu_eager] aten::special_chebyshev_polynomial_w.n_scalar"""
        op_fn = _cpu_op("special_chebyshev_polynomial_w")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_hermite_polynomial_h_x_scalar(self):
        """[cpu_eager] aten::special_hermite_polynomial_h.x_scalar"""
        op_fn = _cpu_op("special_hermite_polynomial_h")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_hermite_polynomial_h_n_scalar(self):
        """[cpu_eager] aten::special_hermite_polynomial_h.n_scalar"""
        op_fn = _cpu_op("special_hermite_polynomial_h")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_hermite_polynomial_he_x_scalar(self):
        """[cpu_eager] aten::special_hermite_polynomial_he.x_scalar"""
        op_fn = _cpu_op("special_hermite_polynomial_he")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_hermite_polynomial_he_n_scalar(self):
        """[cpu_eager] aten::special_hermite_polynomial_he.n_scalar"""
        op_fn = _cpu_op("special_hermite_polynomial_he")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_laguerre_polynomial_l_x_scalar(self):
        """[cpu_eager] aten::special_laguerre_polynomial_l.x_scalar"""
        op_fn = _cpu_op("special_laguerre_polynomial_l")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_laguerre_polynomial_l_n_scalar(self):
        """[cpu_eager] aten::special_laguerre_polynomial_l.n_scalar"""
        op_fn = _cpu_op("special_laguerre_polynomial_l")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_legendre_polynomial_p_x_scalar(self):
        """[cpu_eager] aten::special_legendre_polynomial_p.x_scalar"""
        op_fn = _cpu_op("special_legendre_polynomial_p")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_legendre_polynomial_p_n_scalar(self):
        """[cpu_eager] aten::special_legendre_polynomial_p.n_scalar"""
        op_fn = _cpu_op("special_legendre_polynomial_p")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_t_x_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_t.x_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_t")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_t_n_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_t.n_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_t")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_u_x_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_u.x_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_u")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_u_n_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_u.n_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_u")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_v_x_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_v.x_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_v")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_v_n_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_v.n_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_v")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_w_x_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_w.x_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_w")
        # 创建输入
        n = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(1, n)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")

    def test_cpu_aten_special_shifted_chebyshev_polynomial_w_n_scalar(self):
        """[cpu_eager] aten::special_shifted_chebyshev_polynomial_w.n_scalar"""
        op_fn = _cpu_op("special_shifted_chebyshev_polynomial_w")
        # 创建输入
        x = torch.randn([4, 16], dtype=torch.float32, device="cpu")

        # 前向
        out = op_fn(x, 1)

        # 输出合法性检查（跳过非 float tensor）
        if isinstance(out, (tuple, list)):
            for _i, _t in enumerate(out):
                if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:
                    self.assertFalse(_t.isnan().all(), f"output[{_i}] is all NaN")
        elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:
            self.assertFalse(out.isnan().all(), "output is all NaN")


if __name__ == "__main__":
    run_tests()

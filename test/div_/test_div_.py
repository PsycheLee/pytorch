# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Tensor.div_ 接口功能正确性
API 名称：torch.Tensor.div_
API 签名：div_(other, *, rounding_mode=None) -> Tensor

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | 典型非空张量；未单独测 size-0（与 cat 类用例重复度低）       | 部分覆盖                                       |
| 枚举选项         | rounding_mode 为 None、trunc、floor                          | 已覆盖                                         |
| 参数类型         | other 为 Tensor、Python 标量                               | 已覆盖                                         |
| 传参与不传参     | rounding_mode 省略与显式传入                               | 已覆盖                                         |
| 等价类/边界值    | 同形 Tensor、可广播、非连续 in-place                         | 已覆盖                                         |
| 正常传参场景     | NPU 上 in-place 后 shape/dtype/device 不变；返回 self        | 已覆盖                                         |
| 异常传参场景     | 与除数 Tensor 设备不一致                                     | 已覆盖                                         |
| 混合设备输入     | div_ 二元场景：除数在 CPU 而 self 在 NPU                     | 已覆盖                                         |

未覆盖项及原因：
- 空张量 in-place div_：与常规 shape 行为一致，未单独加例以控制用例体积

注意：本测试仅验证功能正确性（调用不报错、tensor 结构属性符合预期），
     不做精度和数值正确性校验。
"""
import torch
import torch_npu  # noqa: F401

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except ImportError:
    import sys
    import unittest
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


def _positive_denominator(shape, device, dtype=torch.float32):
    return torch.abs(torch.randn(shape, dtype=dtype, device=device)) + 0.5


class TestTensorDiv_(TestCase):
    """Functional tests for torch.Tensor.div_ on NPU."""

    def setUp(self):
        super().setUp()
        self.device_name = torch._C._get_privateuse1_backend_name()
        self.assertEqual(
            self.device_name,
            "npu",
            f"Expected device 'npu', got '{self.device_name}'",
        )
        self.device = torch.device(self.device_name)

    def test_div_npu_inplace_returns_self(self):
        x = torch.randn(3, 4, device=self.device)
        y = _positive_denominator((3, 4), self.device)
        before_shape = x.shape
        before_dtype = x.dtype
        ret = x.div_(y)
        self.assertIs(ret, x)
        self.assertEqual(x.shape, before_shape)
        self.assertEqual(x.dtype, before_dtype)
        self.assertEqual(x.device.type, self.device_name)

    def test_div_npu_scalar_other(self):
        x = torch.randn(2, 5, device=self.device)
        ret = x.div_(2.0)
        self.assertIs(ret, x)
        self.assertEqual(x.shape, torch.Size([2, 5]))

    def test_div_npu_rounding_mode_trunc(self):
        x = torch.tensor([[5.0, -5.0], [3.0, -3.0]], device=self.device)
        ret = x.div_(2.0, rounding_mode="trunc")
        self.assertIs(ret, x)
        self.assertEqual(x.shape, torch.Size([2, 2]))

    def test_div_npu_rounding_mode_floor(self):
        x = torch.tensor([[5.0, -5.0], [3.0, -3.0]], device=self.device)
        ret = x.div_(2.0, rounding_mode="floor")
        self.assertIs(ret, x)
        self.assertEqual(x.shape, torch.Size([2, 2]))

    def test_div_npu_rounding_mode_none_explicit(self):
        x = torch.randn(2, 2, device=self.device)
        y = _positive_denominator((2, 2), self.device)
        ret = x.div_(y, rounding_mode=None)
        self.assertIs(ret, x)

    def test_div_npu_broadcast_rhs(self):
        x = torch.randn(4, 3, device=self.device)
        y = _positive_denominator((1, 3), self.device)
        shape_before = x.shape
        x.div_(y)
        self.assertEqual(x.shape, shape_before)

    def test_div_npu_non_contiguous(self):
        x = torch.randn(6, 4, device=self.device).t()
        self.assertFalse(x.is_contiguous())
        y = _positive_denominator((4, 6), self.device)
        ret = x.div_(y)
        self.assertIs(ret, x)
        self.assertEqual(x.shape, torch.Size([4, 6]))

    def test_div_npu_float16(self):
        x = torch.randn(2, 3, dtype=torch.float16, device=self.device)
        y = _positive_denominator((2, 3), self.device, dtype=torch.float16)
        ret = x.div_(y)
        self.assertEqual(ret.dtype, torch.float16)

    def test_div_npu_bfloat16(self):
        x = torch.randn(2, 3, dtype=torch.bfloat16, device=self.device)
        y = _positive_denominator((2, 3), self.device, dtype=torch.bfloat16)
        ret = x.div_(y)
        self.assertEqual(ret.dtype, torch.bfloat16)

    def test_div_npu_int_tensor(self):
        x = torch.tensor([[10, -20], [30, 40]], dtype=torch.int32, device=self.device)
        y = torch.tensor([[2, 4], [5, 8]], dtype=torch.int32, device=self.device)
        ret = x.div_(y, rounding_mode="trunc")
        self.assertIs(ret, x)
        self.assertEqual(x.dtype, torch.int32)

    def test_div_npu_mixed_device_raises(self):
        x = torch.randn(2, 2, device=self.device)
        y = torch.randn(2, 2)
        with self.assertRaises(RuntimeError):
            x.div_(y)

    def test_div_cpu_baseline(self):
        x = torch.randn(3, 4)
        y = torch.abs(torch.randn(3, 4)) + 0.5
        ret = x.div_(y)
        self.assertIs(ret, x)
        self.assertEqual(x.shape, torch.Size([3, 4]))

    def test_div_cpu_baseline_rounding_trunc(self):
        x = torch.tensor([7.0, -7.0])
        x.div_(3.0, rounding_mode="trunc")
        self.assertEqual(x.shape, torch.Size([2]))


if __name__ == "__main__":
    run_tests()

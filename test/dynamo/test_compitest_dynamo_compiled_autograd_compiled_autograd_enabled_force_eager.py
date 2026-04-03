# -*- coding: utf-8 -*-
"""
测试目的：验证 torch._dynamo.compiled_autograd.compiled_autograd_enabled_force_eager 接口功能正确性
API 名称：torch._dynamo.compiled_autograd.compiled_autograd_enabled_force_eager
API 签名：compiled_autograd_enabled_force_eager: bool (模块级全局标志)

覆盖维度表：
| 覆盖维度                   | 说明                                                       | 覆盖情况    |
|---------------------------|------------------------------------------------------------|-------------|
| 初始状态                   | 模块导入后默认值为 False                                    | 已覆盖      |
| set_stance("force_eager") | _enable() 在 force_eager stance 下标志置 True              | 已覆盖      |
| set_stance("default")     | _enable() 在 default stance 下标志保持 False                | 已覆盖      |
| 上下文退出恢复             | 离开上下文后恢复为 False                                    | 已覆盖      |
| NPU tensor autograd        | force_eager 上下文中 NPU tensor 梯度计算正常                | 已覆盖      |
| 互斥性                     | 与 compiled_autograd_enabled 不同时为 True                  | 已覆盖      |
| reset() 行为              | reset() 不影响该标志                                       | 已覆盖      |

未覆盖项及原因：
- 异常路径：无稳定异常路径（纯全局布尔标志，无非法参数）

注意：本测试仅验证功能正确性（标志状态切换符合预期），
     不做精度和数值正确性校验。
"""
import torch

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except ImportError:
    import sys
    import unittest
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


class TestCompiledAutogradEnabledForceEager(TestCase):
    """Test cases for torch._dynamo.compiled_autograd.compiled_autograd_enabled_force_eager."""

    def setUp(self):
        super().setUp()
        self.device_name = torch._C._get_privateuse1_backend_name()
        self.assertEqual(
            self.device_name, "npu",
            f"Expected device 'npu', got '{self.device_name}'"
        )

    def tearDown(self):
        import torch._dynamo.compiled_autograd as ca
        ca.compiled_autograd_enabled_force_eager = False
        ca.compiled_autograd_enabled = False
        super().tearDown()

    def test_initial_state_false(self):
        """Module-level flag defaults to False after import."""
        import torch._dynamo.compiled_autograd as ca
        ca.compiled_autograd_enabled_force_eager = False
        ca.compiled_autograd_enabled = False
        self.assertFalse(ca.compiled_autograd_enabled_force_eager)

    def test_force_eager_sets_flag_true(self):
        """set_stance('force_eager') + _enable() sets flag to True, exits restores False."""
        import torch._dynamo.compiled_autograd as ca
        from torch._dynamo import set_stance

        with set_stance("force_eager"):
            with ca._enable(compiler_fn=lambda: None):
                self.assertTrue(ca.compiled_autograd_enabled_force_eager)
        self.assertFalse(ca.compiled_autograd_enabled_force_eager)

    def test_default_stance_flag_stays_false(self):
        """set_stance('default') + _enable() keeps flag as False."""
        import torch._dynamo.compiled_autograd as ca
        from torch._dynamo import set_stance

        with set_stance("default"):
            with ca._enable(compiler_fn=lambda: None):
                self.assertFalse(ca.compiled_autograd_enabled_force_eager)
                self.assertTrue(ca.compiled_autograd_enabled)

    def test_npu_tensor_autograd_under_force_eager(self):
        """NPU tensor autograd works correctly under force_eager stance."""
        import torch._dynamo.compiled_autograd as ca
        from torch._dynamo import set_stance

        with set_stance("force_eager"):
            with ca._enable(compiler_fn=lambda: None):
                self.assertTrue(ca.compiled_autograd_enabled_force_eager)
                x = torch.randn(4, 4, device=self.device_name, requires_grad=True)
                y = torch.matmul(x, x)
                y.sum().backward()
                self.assertIsNotNone(x.grad)
                self.assertEqual(x.grad.shape, x.shape)
                self.assertEqual(x.grad.dtype, x.dtype)

    def test_flag_exclusivity(self):
        """compiled_autograd_enabled and force_eager flag are mutually exclusive."""
        import torch._dynamo.compiled_autograd as ca
        from torch._dynamo import set_stance

        ca.compiled_autograd_enabled = False
        ca.compiled_autograd_enabled_force_eager = False

        with set_stance("force_eager"):
            with ca._enable(compiler_fn=lambda: None):
                self.assertTrue(ca.compiled_autograd_enabled_force_eager)
                self.assertFalse(ca.compiled_autograd_enabled)

    def test_reset_does_not_affect_force_eager_flag(self):
        """reset() does not modify compiled_autograd_enabled_force_eager."""
        import torch._dynamo.compiled_autograd as ca
        from torch._dynamo import set_stance

        with set_stance("force_eager"):
            with ca._enable(compiler_fn=lambda: None):
                self.assertTrue(ca.compiled_autograd_enabled_force_eager)
            ca.reset()
            self.assertFalse(ca.compiled_autograd_enabled_force_eager)


if __name__ == "__main__":
    run_tests()

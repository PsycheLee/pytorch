from unittest import skip
import torch

from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)

from torch_npu._inductor import dvm


@dvm.kernel(ktype="vector", dyn_shape=True)
def fused_add_sum_0(k: dvm.Kernel):
    x = k.load([-1, -1, -1], dvm.float32)
    y = k.load([-1, -1, -1], dvm.float32)
    scalar = k.scalar(dvm.float32)
    a = k.add(x, y)
    b = k.add(a, scalar)
    c = k.sum(b, [0, 1], True)
    k.store(c)
    k.set_kernel_info("dvm_add_sum", "dvm_add_sum", [True] * 4)


@dvm.kernel(ktype="split", dyn_shape=True)
def fused_add_sum_1(k: dvm.Kernel):
    x = k.load([-1, -1, -1], dvm.float32)
    y = k.load([-1, -1, -1], dvm.float32)
    scalar = k.scalar(dvm.float32)
    a = k.add(x, y)
    b = k.add(a, scalar)
    c = k.sum(b, [0, 1], True)
    k.store(c)


class TestDvmKernelOp(TestCase):
    def test_dvm_kernel_op(self, dtype, is_dynamic):
        a = torch.normal(0, 0.1, size=(512, 128, 256), dtype=torch.float32).npu()
        b = torch.normal(0, 0.1, size=(512, 1, 256), dtype=torch.float32).npu()
        scalar = 1.22
        expect = torch.sum((a + b + 1.22), dim=[0, 1], keepdim=True)
        result = torch.empty((512, 1, 1), device="npu")
        fused_add_sum_1.run(a, b, scalar, result)
        self.assertEqual(expect, result, atol=1e-3, rtol=1e-3)
        result = fused_add_sum_1(a, b, scalar)
        self.assertEqual(expect, result, atol=1e-3, rtol=1e-3)


instantiate_parametrized_tests(TestDvmKernelOp)

if __name__ == "__main__":
    run_tests()

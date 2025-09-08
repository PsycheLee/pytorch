import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestMamba(TestUtils):
    def foo(self, a, b):
        permute = a.permute(1, 0, 2).contiguous()
        _, _, bt = torch.split(permute, [2048, 4096, 32], 2)
        clone = bt.contiguous()
        clone_1 = clone.contiguous()

        add = clone_1 + b
        y = torch.exp(add)
        log1p = torch.log1p(y)
        where = torch.where(add < 20, add, log1p)
        return add, where, bt

    def test_mamba(self):
        a = torch.randn(4096, 3, 6176, requires_grad=False, dtype=torch.float32, device="npu")
        b = torch.randn(32, requires_grad=False, dtype=torch.float32, device="npu")

        compile_foo = torch.compile(foo, backend="inductor")
        r, s, _ = foo(a, b)
        r1, s1, _ = compile_foo(a, b)
        torch.testing.assert_close(r, r1)
        torch.testing.assert_close(s, s1)


if __name__ == "__main__":
    run_tests()

import torch
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
import torch_npu


class TestAddRearrange(TestUtils):
    def foo(self, a, b, c):
        y = a + b
        y = c + rearrange(y, 'b n s d -> s b (n d)').contiguous()
        return y

    def test_pointwise_cases(self):
        torch_npu._inductor.config.enable_npu_indexing = True

        a, b = [torch.randn(1, 12, 4096, 8, requires_grad=False, dtype=torch.float32, device="npu") for _ in range(2)]
        c = torch.randn(4096, 1, 96, requires_grad=False, dtype=torch.float32, device="npu")

        func = torch.compile(foo, backend="inductor")

        r = func(a, b, c)
        r1 = foo(a, b, c)
        torch.testing.assert_close(r, r1, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    run_tests()

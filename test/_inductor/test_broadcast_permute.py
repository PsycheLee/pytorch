import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu

torch_npu._inductor.config.enable_npu_indexing = True


class TestBroadcastPermute(TestUtils):
    base_shape = (8, 8, 256, 128)

    def foo(self, a, b, c, dim, permute_shape):
        y = a + b
        y = y.sum(dim)
        y = y.unsqueeze(dim)
        y = y.broadcast_to(self.base_shape) + b
        y = c + y.permute(permute_shape)
        return y

    a, b = [torch.randn(self.base_shape, requires_grad=False, dtype=torch.float32, device="npu") for _ in range(2)]
    d = torch.randn(self.base_shape, requires_grad=False, dtype=torch.float32, device="npu")

    @parametrize('shape', [(0, 1, 3, 2), (2, 0, 1, 3), (1, 0, 2, 3), (3, 0, 1, 2), (0, 2, 1, 3)])
    @parametrize('dim', [3, 2, 1, 0])
    def test_broadcast_permute(self, shape, dim):
        c = self.d.permute(shape).contiguous()
        func = torch.compile(foo, backend="inductor")
        r = func(self.a, self.b, c, dim, shape)
        r1 = foo(self.a, self.b, c, dim, shape)
        self.assertEqual(r, r1, rtol=1e-3, atol=1e-3)


instantiate_parametrized_tests(TestBroadcastPermute)

if __name__ == "__main__":
    run_tests()

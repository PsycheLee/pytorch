import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestReshapePermute(TestUtils):
    def foo(self, a, d, shape):
        y = a.reshape(shape)
        y = y.permute(0, 2, 1) + d
        return y

    @parametrize('shape', [(8, 2048, 4), (8, 2048, 3), (8, 526, 3), (50, 526, 3), (50, 526, 129)])
    @parametrize('dtype', ['float32'])
    def test_reshape_and_permute(self, shape, dtype):
        a = self._generate_tensor([shape[0], shape[1] * shape[2]], dtype)
        d = self._generate_tensor([shape[0], shape[2], shape[1]], dtype)

        func = torch.compile(foo, backend="inductor", dynamic=False)

        r = func(a, d, shape)
        r1 = foo(a, d, shape)
        self.assertEqual(r, r1, rtol=1e-3, atol=1e-3)


instantiate_parametrized_tests(TestReshapePermute)

if __name__ == "__main__":
    run_tests()

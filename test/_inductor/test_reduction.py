import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu

torch_npu._inductor.config.enable_npu_indexing = True


class TestReduction(TestUtils):
    def reduction(self, a, b, dim, reduction_type="sum"):
        y = a + b
        if reduction_type == "sum":
            return torch.sum(y, dim)
        if reduction_type == "mean":
            return torch.mean(y, dim)
        return y

    @parametrize('shape', [(1, 1, 1, 1024), (2053, 1023, 7, 9), (8, 8, 1024, 2048), (8, 8, 2048, 1024), 
                 (8, 1024, 2048, 8), (2048, 8, 1024, 8), (2048, 1024, 8, 8)])
    @parametrize('reduction_type', ['sum', 'mean'])
    @parametrize('dim', range(4))
    def test_reduction(self, shape, reduction_type, dim):
        a, b, c = [self._generate_tensor(shape, 'float32') for _ in range(3)]

        reduction_func = torch.compile(reduction, backend="inductor", dynamic=False)
        r = reduction(a, b, dim, reduction_type)
        r1 = reduction_func(a, b, dim, reduction_type)
        self.assertEqual(r, r1, rtol=1e-3, atol=1e-3)


instantiate_parametrized_tests(TestReduction)

if __name__ == "__main__":
    run_tests()

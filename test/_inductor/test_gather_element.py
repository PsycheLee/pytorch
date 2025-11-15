import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


EmbeddingParamInfo = [
    # MMOE gather shape
    [(10001, 128), (2, 128 * 50)],
    [(10001, 64), (2, 128 * 50)],
    [(10001, 32), (2, 128 * 50)],
    [(10001, 16), (2, 128 * 50)],
    [(10001, 8), (2, 128 * 50)],
    [(115538, 32), (2, 128)],
    [(4, 128), (2, 128)],
    [(4, 16), (2, 128)],
    [(4, 64), (2, 128)],
    [(5, 8), (2, 128)],
]


class TestGatherElement(TestUtils):
    def index_func(self, table, indice):
        return torch.ops.aten.gather(table, -1, indice)

    @parametrize('shape_info', EmbeddingParamInfo)
    def test_index(self, shape_info):
        [table_shape, index_shape] = shape_info
        table_dim = min(table_shape[0], table_shape[1])
        indice = torch.randint(0, table_dim, size=table_shape, dtype=torch.int64).npu()
        table = torch.randn(table_shape, requires_grad=False, dtype=torch.float32, device='npu')
        index_triton = torch.compile(self.index_func, backend="inductor", dynamic=False)
        r = self.index_func(table, indice)
        r1 = index_triton(table, indice)
        self.assertEqual(r, r1)

instantiate_parametrized_tests(TestGatherElement)

if __name__ == "__main__":
    run_tests()

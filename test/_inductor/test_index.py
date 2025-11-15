import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu

# table_shape, index_shape
EmbeddingParamInfo = [
    # MMOE gather shape
    [(10001, 128), (1, 128 * 50)],
    [(10001, 64), (1, 128 * 50)],
    [(10001, 32), (1, 128 * 50)],
    [(10001, 16), (1, 128 * 50)],
    [(10001, 8), (1, 128 * 50)],
    [(115538, 32), (1, 128)],
    [(4, 128), (1, 128)],
    [(4, 16), (1, 128)],
    [(4, 64), (1, 128)],
    [(5, 8), (1, 128)],
]


class TestIndex(TestUtils):
    def index_func(self, table, indice):
        return torch.ops.aten.index(table, indice)

    @parametrize('shape_info', EmbeddingParamInfo)
    def test_index(self, shape_info):
        [table_shape, index_shape] = shape_info
        embedding_vocabulary = table_shape[0]
        embedding_dim = table_shape[1]
        indice_x = torch.randint(0, embedding_vocabulary, size=index_shape, dtype=torch.int32).npu()
        indice_y = torch.randint(0, embedding_dim, size=index_shape, dtype=torch.int32).npu()
        indice = torch.concat([indice_x, indice_y], dim=0)
        table = torch.randn(table_shape, requires_grad=False, dtype=torch.float32, device='npu')
        index_triton = torch.compile(self.index_func, backend="inductor", dynamic=False)
        r = self.index_func(table, indice)
        r1 = index_triton(table, indice)
        self.assertEqual(r, r1)

instantiate_parametrized_tests(TestIndex)

if __name__ == "__main__":
    run_tests()

import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


# table_shape, index_shape
EmbeddingParamInfo = [
    # MMOE gather shape
    [(10001, 128), (128, 50)],
    [(10001, 64), (128, 50)],
    [(10001, 32), (128, 50)],
    [(10001, 16), (128, 50)],
    [(10001, 8), (128, 50)],
    [(115538, 32), (128, )],
    [(11734, 128), (128, 50)],
    [(1353406, 8), (128, 50)],
    [(14, 16), (128, )],
    [(179390, 16), (128, )],
    [(1820039, 8), (128, )],
    [(289094, 64), (128, )],
    [(293512, 32), (128, )],
    [(3, 64), (128, )],
    [(315511, 32), (128, 50)],
    [(4, 128), (128, )],
    [(4, 16), (128, )],
    [(4, 64), (128, )],
    [(5, 8), (128, )],
    [(507539, 8), (128, )],
    [(51, 128), (128, )],
    [(51, 64), (128, )],
    [(51, 32), (128, )],
    [(51, 16), (128, )],
    [(51, 8), (128, )],
    [(7335, 8), (128, )],
    [(8, 16), (128, )],
    [(81913, 64), (128, 38)],
    [(8202, 128), (128, )],
    [(97182, 32), (128, 50)],
    [(98, 32), (128, 1)],
    [(98166, 16), (128, 38)],
]


class TestAtenEmbedding(TestUtils):
    def embedding(self, embedding_table, index):
        return torch.ops.aten.embedding.default(embedding_table, index)

    @parametrize('shape_info', EmbeddingParamInfo)
    def test_aten_embedding(self, shape_info):
        [table_shape, index_shape] = shape_info
        embedding_vocabulary = table_shape[0]
        index = torch.randint(0, embedding_vocabulary, size=index_shape, dtype=torch.int32).npu()
        embedding_table = torch.randn(table_shape, requires_grad=False, dtype=torch.float32, device='npu')
        embedding_triton = torch.compile(self.embedding, backend="inductor", dynamic=False)
        r = self.embedding(embedding_table, index)
        r1 = embedding_triton(embedding_table, index)
        self.assertEqual(r, r1)

instantiate_parametrized_tests(TestAtenEmbedding)

if __name__ == "__main__":
    run_tests()

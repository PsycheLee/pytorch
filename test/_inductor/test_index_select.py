import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestIndexSelect(TestUtils):
    def index_select(self, embedding_table, index):
        return torch.index_select(embedding_table, 0, index)

    def test_index_select(self):
        index = torch.randint(0, 9000, size=(4000, ), dtype=torch.int32).npu()
        embedding_table = torch.randn((9000, 128), requires_grad=False, dtype=torch.float32, device='npu')
        index_select_triton = torch.compile(self.index_select, backend="inductor", dynamic=False)
        r = self.index_select(embedding_table, index)
        r1 = index_select_triton(embedding_table, index)
        self.assertEqual(r, r1)

instantiate_parametrized_tests(TestIndexSelect)

if __name__ == "__main__":
    run_tests()

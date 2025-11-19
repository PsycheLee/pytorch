import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestGatherElement(TestUtils):
    def index_func(self, table, indice):
        unsqueeze = torch.ops.aten.unsqueeze.default(indice, 2)
        expand = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 128])
        return torch.ops.aten.gather(table, 1, expand)

    def test_index(self):
        indice = torch.randint(0, 8, size=(128, 8), dtype=torch.int64).npu()
        table = torch.randn((128, 8, 128), requires_grad=False, dtype=torch.float32, device='npu')
        index_triton = torch.compile(self.index_func, backend="inductor", dynamic=False)
        r = self.index_func(table, indice)
        r1 = index_triton(table, indice)
        self.assertEqual(r, r1)

instantiate_parametrized_tests(TestGatherElement)

if __name__ == "__main__":
    run_tests()

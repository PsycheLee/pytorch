import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestStorePermute(TestUtils):
    def store_permute(self, bmm_25, arg113_1):
        view_157: "f16[10, 4, 15, 4, 4, 1, 255, 1]" = torch.ops.aten.view.default(bmm_25, [10, 4, 15, 4, 4, 1, 255, 1])
        permute_95: "f16[10, 15, 255, 4, 4, 4, 1, 1]" = torch.ops.aten.permute.default(view_157, [0, 2, 6, 3, 1, 4, 5, 7])
        view_158: "f16[10, 15, 255, 4, 4, 4]" = torch.ops.aten.view.default(permute_95, [10, 15, 255, 4, 4, 4])
        add_57: "f16[10, 15, 255, 4, 4, 4]" = torch.ops.aten.add.Tensor(view_158, arg113_1)
        tanh_1: "f16[10, 15, 255, 4, 4, 4]" = torch.ops.aten.tanh.default(add_57)
        clone_40: "f16[10, 15, 255, 4, 4, 4]" = torch.ops.aten.clone.default(tanh_1, memory_format=torch.contiguous_format)
        return clone_40

    def test_store_permute(self):
        buf400 = torch.empty_strided((10, 15, 255, 4, 4, 4), (244800, 16320, 64, 16, 4, 1), device='npu:0', dtype=torch.float16)
        buf391 = torch.rand_strided((40, 240, 255), (61200, 255, 1), device='npu:0', dtype=torch.float16)
        arg113_1 = torch.rand_strided((1, 1, 1, 4, 4, 4), (64, 64, 64, 16, 4, 1), device='npu:0', dtype=torch.float16)
        compiled_func = torch.compile(store_permute, backend='inductor')
        r = store_permute(buf391, arg113_1)
        r1 = compiled_func(buf391, arg113_1)
    
        self.assertEqual(r, r1, rtol=0.01, atol=0.01)


if __name__ == "__main__":
    run_tests()

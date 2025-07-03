import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class Test_issue61(TestUtils):
    def test_fx_graph(self, view_12, embedding_1):
        permute_7 = torch.ops.aten.permute.default(embedding_1, [2, 0, 1])
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(permute_7, 0)
        slice_3 = torch.ops.aten.slice.Tensor(unsqueeze_2, 0, 0, 9223372036854775807)
        slice_4 = torch.ops.aten.slice.Tensor(slice_3, 1, 0, 9223372036854775807)
        slice_5 = torch.ops.aten.slice.Tensor(slice_4, 2, -128, 9223372036854775807)
        slice_6 = torch.ops.aten.slice.Tensor(slice_5, 3, 0, 9223372036854775807)
        add_5 = torch.ops.aten.add.Tensor(view_12, slice_6)
        view_13 = torch.ops.aten.view.default(add_5, [384, 128, 128])
        view_14 = torch.ops.aten.view.default(view_13, [64, 6, 128, 128])
        return view_14

    def test_issue54(self):
        buf85 = torch.empty_strided((64, 6, 128, 128), (98304, 16384, 128, 1), device='npu', dtype=torch.float32)
        buf84 = torch.empty_strided((128, 128, 6), (768, 6, 1), device='npu', dtype=torch.float32)
        model = torch.compile(self.test_fx_graph, backend="inductor")
        data_t = model(buf85, buf84)
        data = self.test_fx_graph(buf85, buf84)
        self.assertEqual(data, data_t, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    run_tests()

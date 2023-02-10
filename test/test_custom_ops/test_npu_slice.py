import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

class TestNpuSlice(TestCase):
    def _npu_slice(self, input1, offset, sizes):
        input_dim = input1.size()
        num_dim = input_dim.size()
        for i in range(num_dim):
            input1 = torch.index_select(input=input1,
                                        dim=i,
                                        index=torch.tensor([j for j in range(offset[i], offset[i] + sizes[i])]))
        return input1

    def npu_op_exec(self, input1, offset, sizes):
        output = torch.npu_slice(input1, offset, sizes)
        return output

    def split_op_exec(self, input1, offset, sizes):
        output = self._npu_slice(input1, offset, sizes)
        return output

    @Dtypes(torch.float, torch.half, torch.int32, torch.uint8, torch.int8, torch.int16, torch.long)
    def test_slice(self, dtype):
        input_data = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]).npu().to(dtype)
        split_out = self.split_op_exec(input_data, [0, 0], [2, 2])
        exp_out = self.npu_op_exec(input_data, [0, 0], [2, 2])
        self.assertRtolEqual(split_out, exp_out)
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


class TestDefault(TestCase):
    def test_isnan(self, device="npu"):
        cpu_input = torch.arange(1., 10)
        npu_input = cpu_input.npu()

        cpu_output = torch.isnan(cpu_input)
        npu_output = torch.isnan(npu_input)
        self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_unfold(self, device="npu"):
        cpu_input = torch.arange(1., 8)
        npu_input = cpu_input.npu()

        cpu_output = cpu_input.unfold(0, 2, 1)
        npu_output = npu_input.unfold(0, 2, 1)
        self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_tensordot_out(self):
        cpu_input1 = torch.arange(60.).reshape(3, 4, 5)
        cpu_input2 = torch.arange(24.).reshape(4, 3, 2)
        cpu_out = torch.zeros((5, 2))

        npu_input1 = cpu_input1.npu()
        npu_input2 = cpu_input2.npu()
        npu_out = cpu_out.npu()

        cpu_output = torch.tensordot(cpu_input1, cpu_input2, dims=([1, 0], [0, 1]), out=cpu_out)
        npu_output = torch.tensordot(npu_input1, npu_input2, dims=([1, 0], [0, 1]), out=npu_out)
        self.assertRtolEqual(cpu_output, npu_output.cpu())


if __name__ == "__main__":
    run_tests()

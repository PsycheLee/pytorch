import copy
import unittest

import torch
import torch.nn.functional as F
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor

DEVICE_NAME = torch_npu.npu.get_device_name(0)[:10]

class TestLinearFunctions(TestCase):
    def test_linear(self):
        cpu_input, npu_input = create_common_tensor([torch.float16, 2, [2, 3, 4]], 0, 1)
        cpu_weight, npu_weight = create_common_tensor([torch.float16, 2, [3, 4]], 0, 1)

        cpu_output = F.linear(cpu_input, cpu_weight)
        npu_output = F.linear(npu_input, npu_weight)

        self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A',
        "fp32 is not supported on 910A, skip this ut for this device type!")
    def test_linear_32(self):
        cpu_input, npu_input = create_common_tensor([torch.float32, 2, [2, 3, 4]], 0, 1)
        cpu_weight, npu_weight = create_common_tensor([torch.float32, 2, [3, 4]], 0, 1)

        cpu_output = F.linear(cpu_input, cpu_weight)
        npu_output = F.linear(npu_input, npu_weight)

        self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())
    
    def test_bilinear(self):
        cpu_input1, npu_input1 = create_common_tensor([torch.float16, 2, [10, 30]], 0, 1)
        cpu_input2, npu_input2 = create_common_tensor([torch.float16, 2, [10, 40]], 0, 1)
        cpu_weight, npu_weight = create_common_tensor([torch.float16, 2, [5, 30, 40]], 0, 1)
        cpu_bias, npu_bias = create_common_tensor([torch.float16, 2, [5]], 0, 1)

        cpu_output = F.bilinear(cpu_input1, cpu_input2, cpu_weight, cpu_bias)
        npu_output = F.bilinear(npu_input1, npu_input2, npu_weight, npu_bias)

        self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A',
        "fp32 is not supported on 910A, skip this ut for this device type!")
    def test_bilinear_32(self):
        cpu_input1, npu_input1 = create_common_tensor([torch.float16, 2, [10, 30]], 0, 1)
        cpu_input2, npu_input2 = create_common_tensor([torch.float16, 2, [10, 40]], 0, 1)
        cpu_weight, npu_weight = create_common_tensor([torch.float16, 2, [5, 30, 40]], 0, 1)
        cpu_bias, npu_bias = create_common_tensor([torch.float16, 2, [5]], 0, 1)

        cpu_output = F.bilinear(cpu_input1, cpu_input2, cpu_weight, cpu_bias)
        npu_output = F.bilinear(npu_input1, npu_input2, npu_weight, npu_bias)

        self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())


if __name__ == "__main__":
    run_tests()

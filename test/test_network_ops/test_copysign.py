# Copyright (c) 2020 Huawei Technologies Co., Ltd
# Copyright (c) 2019, Facebook CORPORATION.
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestCopySign(TestCase):

    def cpu_op_exec(self, input1, input2):
        output = torch.copysign(input1, input2)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, input2):
        output = torch.copysign(input1, input2)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_out_exec(self, input1, input2, input3):
        torch.copysign(input1, input2, out=input3)
        input3 = input3.numpy()
        return input3

    def npu_op_out_exec(self, input1, input2, input3):
        torch.copysign(input1, input2, out=input3)
        input3 = input3.to("cpu")
        input3 = input3.numpy()
        return input3

    def cpu_inp_op_exec(self, input1, input2):
        input1.copysign_(input2)
        input1 = input1.numpy()
        return input1

    def npu_inp_op_exec(self, input1, input2):
        input1.copysign_(input2)
        input1 = input1.to("cpu")
        input1 = input1.numpy()
        return input1

    def test_copysign_shape_format_fp16(self, device="npu"):
        format_list = [0, 3, 4, 29]
        shape_list = [1, (64, 10), (32, 3, 3), (256, 2048, 7, 7), (2, 0, 2)]
        shape_format = [[np.float16, i, j] for i in format_list for j in shape_list]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, -100, 100)
            cpu_input1 = cpu_input1.to(torch.float32)
            cpu_input2 = cpu_input2.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_shape_format_fp32(self, device="npu"):
        format_list = [0, 3, 4, 29]
        shape_list = [1, (64, 10), (32, 3, 3), (256, 2048, 7, 7)]
        shape_format = [[np.float32, i, j] for i in format_list for j in shape_list]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, -100, 100)
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec(npu_input1, npu_input2)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_shape_format_out_fp32(self, device="npu"):
        format_list = [0]
        shape_list = [1, (64, 10), (32, 3, 3), (256, 2048, 7, 7)]
        shape_format = [[np.float32, i, j] for i in format_list for j in shape_list]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, -100, 100)
            cpuout = torch.randn(6, dtype=torch.float32)
            npuout = torch.randn(6, dtype=torch.float32).to("npu")
            cpu_output = self.cpu_op_out_exec(cpu_input1, cpu_input2, cpuout)
            npu_output = self.npu_op_out_exec(npu_input1, npu_input2, npuout)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_shape_format_inp_fp32(self, device="npu"):
        format_list = [0]
        shape_list = [1, (64, 10), (32, 3, 3), (256, 2048, 7, 7)]
        shape_format = [[np.float32, i, j] for i in format_list for j in shape_list]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, -100, 100)
            cpu_output = self.cpu_inp_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_inp_op_exec(npu_input1, npu_input2)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_shape_format_inp_boardcast_fp32(self, device="npu"):
        item1 = [np.float32, 0, (256, 2048, 7, 7)]
        item2 = [np.float32, 0, (7)]
        cpu_input1, npu_input1 = create_common_tensor(item1, -100, 100)
        cpu_input2, npu_input2 = create_common_tensor(item2, -100, 100)
        cpu_output = self.cpu_inp_op_exec(cpu_input1, cpu_input2)
        npu_output = self.npu_inp_op_exec(npu_input1, npu_input2)
        self.assertRtolEqual(cpu_output, npu_output)\

    def test_copysign_shape_format_inp_boardcast_mix_dtype(self, device="npu"):
        item1 = [np.float16, 0, (256, 2048, 7, 7)]
        item2 = [np.float64, 0, (7)]
        cpu_input1, npu_input1 = create_common_tensor(item1, -100, 100)
        cpu_input2, npu_input2 = create_common_tensor(item2, -100, 100)
        cpu_output = self.cpu_inp_op_exec(cpu_input1, cpu_input2)
        npu_output = self.npu_inp_op_exec(npu_input1, npu_input2)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_mix_dtype(self, device="npu"):
        npu_input1, npu_input2 = create_common_tensor([np.int32, 0, (2, 3)], -100, 100)
        npu_input3, npu_input4 = create_common_tensor([np.float32, 0, (2, 3)], -100, 100)
        cpu_output = self.cpu_op_exec(npu_input1, npu_input3)
        npu_output = self.npu_op_exec(npu_input2, npu_input4)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_scalar_dtype_1(self, device="npu"):
        cpu_input1, npu_input1 = create_common_tensor([np.int16, 0, (2, 3)], -100, 100)
        cpu_output = self.cpu_op_exec(cpu_input1, 0.0)
        npu_output = self.npu_op_exec(npu_input1, 0.0)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_scalar_dtype_2(self, device="npu"):
        cpu_input1, npu_input1 = create_common_tensor([np.float32, 0, (2, 3)], -100, 100)
        cpu_output = self.cpu_op_exec(cpu_input1, -0.0)
        npu_output = self.npu_op_exec(npu_input1, -0.0)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_copysign_scalar_dtype_3(self, device="npu"):
        cpu_input1, npu_input1 = create_common_tensor([np.float64, 0, (2, 3)], -100, 100)
        cpu_output = self.cpu_op_exec(cpu_input1, -1)
        npu_output = self.npu_op_exec(npu_input1, -1)
        self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()

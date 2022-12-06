# Copyright (c) 2020, Huawei Technologies.All rights reserved.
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


class TestRepeatInterleave(TestCase):

    def cpu_op_exec(self, input1, input2, input3):
        output = torch.repeat_interleave(input1, input2, dim=input3)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, input2, input3):
        output = torch.repeat_interleave(input1, input2, dim=input3)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec_tensor(self, input1, input2, input3):
        output = torch.repeat_interleave(input1, input2, dim=input3)
        output = output.numpy()
        return output

    def npu_op_exec_tensor(self, input1, input2, input3):
        output = torch.repeat_interleave(input1, input2, dim=input3)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_shape_format_int64(self, device='npu'):
        format_list = [2]
        shape_list = [[5, 5, 5], [2, 48, 48]]
        repeats_list = [8]
        dim_list = [0, 1, 2]
        shape_format = [
            [[np.int64, i, j], p, v]
            for i in format_list
            for j in shape_list
            for p in repeats_list
            for v in dim_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input1, item[1], item[2])
            npu_output = self.npu_op_exec(npu_input1, item[1], item[2])
            self.assertRtolEqual(cpu_output, npu_output)

    def test_shape_format_float32(self, device='npu'):
        format_list = [2]
        shape_list = [[5, 5, 5], [2, 48, 48]]
        repeats_list = [8]
        dim_list = [0, 1, 2]
        shape_format = [
            [[np.float32, i, j], p, v]
            for i in format_list
            for j in shape_list
            for p in repeats_list
            for v in dim_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input1, item[1], item[2])
            npu_output = self.npu_op_exec(npu_input1, item[1], item[2])
            self.assertRtolEqual(cpu_output, npu_output)

    def test_shape_format_tensor(self, device='npu'):
        format_list = [2]
        shape_list = [[2, 7, 3], [2, 48, 3]]
        repeats_list = [4, 2, 3]
        dim_list = [2]
        shape_format = [
            [[np.int64, i, j], p, v]
            for i in format_list
            for j in shape_list
            for p in repeats_list
            for v in dim_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 100)
            cpu_repeat = torch.tensor(item[1])
            npu_repeat = cpu_repeat.npu()
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_repeat, item[2])
            npu_output = self.npu_op_exec(npu_input1, npu_repeat, item[2])
            self.assertRtolEqual(cpu_output, npu_output)

if __name__ == '__main__':
    run_tests()

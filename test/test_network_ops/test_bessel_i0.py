# Copyright (c) 2022, Huawei Technologies.All rights reserved.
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


class TestBesselI0(TestCase):

    def cpu_op_exec(self, input1):
        output = torch.i0(input1)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1):
        output = torch.i0(input1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_bessel_i0_shape_fp64(self):
        format_list = [0]
        shape_list = [(5), (3, 3), (2, 3, 4), (3, 5, 2, 4), (6, 4, 2, 3, 3)]
        shape_format = [
            [np.float64, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 30)
            cpu_output = self.cpu_op_exec(cpu_input1)
            npu_output = self.npu_op_exec(npu_input1)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_bessel_i0_shape_fp32(self):
        format_list = [0]
        shape_list = [(5), (3, 3), (2, 3, 4), (3, 5, 2, 4), (6, 4, 2, 3, 3)]
        shape_format = [
            [np.float32, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 30)
            cpu_output = self.cpu_op_exec(cpu_input1)
            npu_output = self.npu_op_exec(npu_input1)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_bessel_i0_shape_fp16(self):
        format_list = [0]
        shape_list = [(5), (3, 3), (2, 3, 4), (3, 5, 2, 4), (6, 4, 2, 3, 3)]
        shape_format = [
            [np.float16, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 10)
            cpu_input1 = cpu_input1.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input1)
            npu_output = self.npu_op_exec(npu_input1)
            cpu_output = cpu_output.astype(np.float16)
            self.assertRtolEqual(cpu_output, npu_output, prec16=1.e-2)


if __name__ == '__main__':
    run_tests()

# Copyright (c) 2022, Huawei Technologies. All rights reserved.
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


class Testpolygamma(TestCase):

    def cpu_op_exec(self, n, input):
        output = torch.polygamma(n, input)
        return output.numpy()

    def npu_op_exec(self, n, input):
        y = torch.polygamma(n, input)
        y = y.to("cpu").numpy()
        return y

    def npu_op_exec_out(self, n, input, output):
        torch.polygamma(n, input, out=output)
        out = output.to("cpu").numpy()
        return out

    def test_polygamma_shape_format_fp32(self):
        dtype_list = [np.float32]
        format_list = [-1]
        # Note:
        # precision may be lost if the magnitudes of the elements of input are large
        shape_list = [(30), (64, 10), (31, 1, 3)]
        shape_format = [
            [[d, i, j], k] for d in dtype_list for i in format_list
            for j in shape_list for k in range(1, 5)
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 1, 10)
            npu_out, npu_out = create_common_tensor(item[0], 1, 10)
            cpu_output1 = self.cpu_op_exec(item[1], cpu_input)
            npu_output1 = self.npu_op_exec(item[1], npu_input)
            npu_output1_out = self.npu_op_exec_out(item[1], npu_input, npu_out)

            self.assertRtolEqual(cpu_output1, npu_output1)
            self.assertRtolEqual(cpu_output1, npu_output1_out)

    def test_polygamma_shape_format_fp16(self):
        def cpu_op_exec_fp16(n, input1):
            input1 = input1.to(torch.float32)
            output = torch.polygamma(n, input1)
            output = output.numpy()
            output = output.astype(np.float16)
            return output
        
        dtype_list = [np.float16]
        format_list = [-1]
        # Note:
        # precision may be lost if the magnitudes of the elements of input are large
        shape_list = [(30), (64, 10), (31, 1, 3)]
        shape_format = [
            [[d, i, j], k] for d in dtype_list for i in format_list
            for j in shape_list for k in range(1, 5)
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 1, 10)
            npu_out, npu_out = create_common_tensor(item[0], 1, 10)
            cpu_output1 = cpu_op_exec_fp16(item[1], cpu_input)
            npu_output1 = self.npu_op_exec(item[1], npu_input)
            npu_output1_out = self.npu_op_exec_out(item[1], npu_input, npu_out)

            self.assertRtolEqual(cpu_output1, npu_output1)
            self.assertRtolEqual(cpu_output1, npu_output1_out)


if __name__ == "__main__":
    run_tests()

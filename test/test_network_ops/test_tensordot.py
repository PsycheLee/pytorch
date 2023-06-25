# Copyright (c) 2023, Huawei Technologies.All rights reserved.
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


class TestAbs(TestCase):
    def cpu_op_exec(self, input1, input2, dims):
        output = torch.tensordot(input1, input2, dims=dims)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, input2, dims):
        output = torch.tensordot(input1, input2, dims=dims)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_out_op_exec(self, input1, input2, dims, out):
        torch.tensordot(input1, input2, dims=dims, out=out)
        output = out.to("cpu")
        output = output.numpy()
        return output

    def test_tensordot_shape_format(self):
        format_list = [0, 3]
        shape_dim_list = [
            [[3, 4, 5], [4, 3, 2], [[1, 0], [0, 1]]],
            [[3, 4, 5], [4, 5, 6], 2],
            [[3, 5, 4, 6], [6, 4, 5, 3], [[2, 1, 3], [1, 2, 0]]],
        ]
        dtype_list = [np.float16, np.float32, np.int32]
        shape_format = [
            [[dtype, i, j[0]], [dtype, i, j[1]], j[2]]
            for i in format_list
            for j in shape_dim_list
            for dtype in dtype_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            cpu_input2, npu_input2 = create_common_tensor(item[1], -10, 10)
            dims = item[2]
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2, dims=dims)
            npu_output = self.npu_op_exec(npu_input1, npu_input2, dims=dims)
            self.assertRtolEqual(cpu_output, npu_output)
            result_info = item[0][:2] + list(cpu_output.shape)
            _, npu_out = create_common_tensor(result_info, -10, 10)
            npu_output = self.npu_out_op_exec(npu_input1, npu_input2, dims=dims, out=npu_out)
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == '__main__':
    run_tests()

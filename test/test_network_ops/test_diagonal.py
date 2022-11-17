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

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestDiagonal(TestCase):

    def cpu_op_exec(self, input1, offset, dim1, dim2):
        output = torch.diagonal(input1, offset=offset, dim1=dim1, dim2=dim2)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, offset, dim1, dim2):
        output = torch.diagonal(input1, offset=offset, dim1=dim1, dim2=dim2)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_diagonal_common_shape_format_double(self):
        shape_format = [
            [[np.double, -1, [5, 4]], 0, 0, 1],  # test the condition of 2-dimension
            [[np.double, -1, [5, 4, 6]], -3, 0, 1],  # test the condition of 3-dimension
            [[np.double, -1, [5, 4, 6, 2]], 2, 2, 1],  # test the condition of 4-dimension
            [[np.double, -1, [5, 4, 6, 2, 3]], 4, -1, -2],  # test the condition of 5-dimension
            [[np.double, -1, [5, 4, 6, 2, 3, 7]], 0, 1, -2],  # test the condition of 6-dimension
            [[np.double, -1, [5, 4, 6, 2, 3, 7, 5]], 1, 0, -1],  # test the condition of 7-dimension
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input, item[1], item[2], item[3])
            npu_output = self.npu_op_exec(npu_input, item[1], item[2], item[3])
            self.assertRtolEqual(cpu_output, npu_output)

    def test_diagonal_common_shape_format_fp32(self):
        shape_format = [
            [[np.float32, -1, [5, 4]], 0, 0, 1],  # test the condition of 2-dimension
            [[np.float32, -1, [5, 4, 6]], -3, 0, 1],  # test the condition of 3-dimension
            [[np.float32, -1, [5, 4, 6, 2]], 2, 2, 1],  # test the condition of 4-dimension
            [[np.float32, -1, [5, 4, 6, 2, 3]], 4, -1, -2],  # test the condition of 5-dimension
            [[np.float32, -1, [5, 4, 6, 2, 3, 7]], 0, 1, -2],  # test the condition of 6-dimension
            [[np.float32, -1, [5, 4, 6, 2, 3, 7, 5]], 1, 0, -1],  # test the condition of 7-dimension
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input, item[1], item[2], item[3])
            npu_output = self.npu_op_exec(npu_input, item[1], item[2], item[3])
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == '__main__':
    run_tests()

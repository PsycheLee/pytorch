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


class TestCountNonZero(TestCase):

    def cpu_op_exec(self, inp, dims=None):
        if dims is None:
            output = torch.count_nonzero(inp)
        else:
            output = torch.count_nonzero(inp, dim=dims)
        output = output.numpy()
        return output

    def npu_op_exec(self, inp, dims=None):
        if dims is None:
            output = torch.count_nonzero(inp)
        else:
            output = torch.count_nonzero(inp, dim=dims)
        output = output.to('cpu').numpy()
        return output

    def cpu_op_exec_self(self, inp, dims=None):
        if dims is None:
            output = inp.count_nonzero()
        else:
            output = inp.count_nonzero(dim=dims)
        output = output.numpy()
        return output

    def npu_op_exec_self(self, inp, dims=None):
        if dims is None:
            output = inp.count_nonzero()
        else:
            output = inp.count_nonzero(dim=dims)
        output = output.to('cpu').numpy()
        return output

    def count_nonzero_result(self, shape_format, dims):
        # Not for uint16, uint32, uint64.
        # Pytorch does not support but AICPU does.
        for item, j in zip(shape_format, dims):
            cpu_input, npu_input = create_common_tensor(item, 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input, j)
            npu_output = self.npu_op_exec(npu_input, j)
            cpu_output_self = self.cpu_op_exec_self(cpu_input, j)
            npu_output_self = self.npu_op_exec_self(npu_input, j)
            cpu_output = cpu_output.astype(npu_output.dtype)
            cpu_output_self = cpu_output_self.astype(npu_output_self.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_output_self, npu_output_self)

    def test_float16(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.float16, 2, i] for i in shape_list]
        dims = [None]*len(shape_format)
        self.count_nonzero_result(shape_format, dims)

    def test_float32(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.float32, 2, i] for i in shape_list]
        dims = [0]*len(shape_format)
        self.count_nonzero_result(shape_format, dims)

    def test_float64(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.float64, 2, i] for i in shape_list]
        dims = [-1]*len(shape_format)
        self.count_nonzero_result(shape_format, dims)

    def test_int8(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.int8, 2, i] for i in shape_list]
        dims = [(0)]*len(shape_format)
        self.count_nonzero_result(shape_format, dims)

    def test_int16(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.int16, 2, i] for i in shape_list]
        dims = [(0), (0, 1), (1, 2), (2, 3)]
        self.count_nonzero_result(shape_format, dims)

    def test_int32(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.int32, 2, i] for i in shape_list]
        dims = [(0), (0, 1), (-1, 1), (2, -3)]
        self.count_nonzero_result(shape_format, dims)

    def test_int64(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.int64, 2, i] for i in shape_list]
        dims = [(), (0,), (-1, 1, -3), (0, 2, -3)]
        self.count_nonzero_result(shape_format, dims)

    def test_uint8(self):
        shape_list = [(2), (2, 3), (2, 3, 4), (2, 3, 4, 5)]
        shape_format = [[np.uint8, 2, i] for i in shape_list]
        dims = [(0), (0, 1), (-1, 1), (1, 2)]
        self.count_nonzero_result(shape_format, dims)


if __name__ == "__main__":
    run_tests()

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


class TestNpuMaskedFillRange(TestCase):
    def custom_op_exec(self, input1, start, end, value, axis):
        dim = input1.dim()
        out = input1.clone()
        start_shape = start.shape
        def fill_each_pos(i, j, k, dim, axis, out, value):
            if dim == 1:
                out[k] = value[i]
            elif dim == 2:
                if axis == 0:
                    out[k, :] = value[i]
                else:
                    out[j, k] = value[i]
            elif dim == 3:
                if axis == 0:
                    out[k, :, :] = value[i]
                elif axis == 1:
                    out[:, k, :] = value[i]
                else:
                    out[j, :, k] = value[i]

        for i in range(start_shape[0]):
            for j in range(start_shape[1]):
                for k in range(start[i, j], end[i, j]):
                    fill_each_pos(i, j, k, dim, axis, out, value)

        return out.cpu().numpy()

    def npu_op_exec(self, input1, start, end, value, axis):
        out = torch_npu.npu_masked_fill_range(input1, start, end, value, axis)
        out = out.cpu().numpy()
        return out

    def test_npu_masked_fill_range(self):
        shape_format = [
            [[np.float32, -1, [32, 64, 1688]],
                [list(range(0, 32))],
                [list(range(6, 38))], [[1], torch.float32], 2],
            [[np.float16, -1, [32, 64, 1688]],
                [list(range(0, 32))],
                [list(range(6, 38))], [[1], torch.float16], 2],
            [[np.int32, -1, [32, 64, 1688]],
                [list(range(0, 32))],
                [list(range(6, 38))], [[1], torch.int32], 2],
            [[np.int8, -1, [32, 64, 1688]],
                [list(range(0, 32))],
                [list(range(6, 38))], [[1], torch.int8], 2],
        ]
        for item in shape_format:
            axis = item[-1]
            _, npu_input1 = create_common_tensor(item[0], 1, 100)
            npu_start = torch.tensor(item[1], dtype=torch.int32).npu()
            npu_end = torch.tensor(item[2], dtype=torch.int32).npu()
            npu_value = torch.tensor(item[3][0], dtype=item[3][1]).npu()
            custom_output = self.custom_op_exec(npu_input1, npu_start, npu_end, npu_value, axis)
            npu_output = self.npu_op_exec(npu_input1, npu_start, npu_end, npu_value, axis)
            self.assertRtolEqual(custom_output, npu_output)

        _input = torch.rand(4, 4).npu()
        start = torch.tensor([[0, 1, 2]], dtype=torch.int32).npu()
        end = torch.tensor([[1, 2, 3]], dtype=torch.int32).npu()
        value = torch.tensor([1], dtype=torch.float).npu()

        output1 = self.custom_op_exec(_input, start, end, value, 1)
        output2 = self.npu_op_exec(_input, start, end, value, 1)
        self.assertRtolEqual(output1, output2)


if __name__ == "__main__":
    run_tests()

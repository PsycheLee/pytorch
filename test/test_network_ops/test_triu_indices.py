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


class TestTriuIndices(TestCase):

    def cpu_op_exec(self, row, col, offset, dtype):
        output = torch.triu_indices(row=row, col=col, offset=offset, dtype=dtype)
        output = output.numpy()
        return output

    def npu_op_exec(self, row, col, offset, dtype):
        output = torch.triu_indices(row=row, col=col, offset=offset, dtype=dtype, device="npu")
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_triu_indices_common_shape_format(self):
        shape_format = [
            [3, 3, 0, torch.int32], 
            [6, 3, 1, torch.int32],
            [2, 2, 1, torch.int64],
            [4, 1, -2, torch.int64],
        ]
        for item in shape_format:
            cpu_output = self.cpu_op_exec(item[0], item[1], item[2], item[3])
            npu_output = self.npu_op_exec(item[0], item[1], item[2], item[3])
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == '__main__':
    run_tests()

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


class TestLogNormalReverse(TestCase):
    def cpu_op_exec(self, input1, mean, std):
        output = input1.log_normal_(mean, std)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, mean, std): 
        output = input1.log_normal_(mean, std)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_fills_shape_format_fp16(self, device='npu'):
        shape_format = [
            [[np.float64, 0, (26, 42)]],
            [[np.float64, 0, (32, 15, 10)]],
            [[np.float64, 0, (21, 12, 54, 55)]],
            [[np.float64, 0, (33, 14, 32, 24, 12)]],
        ]
        mean = 2.0
        std = 1.0
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input1, mean, std)
            npu_output = self.npu_op_exec(npu_input1, mean, std)
            assert(cpu_output.shape == npu_output.shape)

    def test_fill_shape_format_fp32(self, device='npu'):
        shape_format = [
            [[np.float64, 0, (26, 42)]],
            [[np.float64, 0, (32, 15, 10)]],
            [[np.float64, 0, (21, 12, 54, 55)]],
            [[np.float64, 0, (33, 14, 32, 24, 12)]],
        ]
        mean = 2.0
        std = 1.0
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input1, mean, std)
            npu_output = self.npu_op_exec(npu_input1, mean, std)
            assert(cpu_output.shape == npu_output.shape)


if __name__ == "__main__":
    run_tests()
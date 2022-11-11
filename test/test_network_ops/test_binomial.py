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


class TestBinomial(TestCase):
    def cpu_op_exec(self, count, prob):
        output = torch.binomial(count, prob)
        output = output.numpy()
        return output

    def npu_op_exec(self, count, prob):
        output = torch.binomial(count, prob)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_binomial_float32_common_shape_format(self):
        shape_format = [
            [[np.float32, 0, (10)], [np.float32, 0, ()]],
            [[np.float32, 0, (4, 4)], [np.float32, 0, (4, 1)]],
            [[np.float32, 0, (3, 3, 3)], [np.float32, 0, (3, 3, 1)]],
            [[np.float32, 0, (4, 4, 4, 4)], [np.float32, 0, (4, 4, 4, 4)]],
            [[np.float32, 0, (5, 5, 5, 5, 5)], [np.float32, 0, (5, 5, 5, 5, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item[1], 0, 1)
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            torch.manual_seed(123)
            npu_output1 = self.npu_op_exec(npu_input1, npu_input2)
            torch.manual_seed(123)
            npu_output2 = self.npu_op_exec(npu_input1, npu_input2)
            self.assertRtolEqual(npu_output1, npu_output2)

    def test_binomial_float16_common_shape_format(self):
        shape_format = [
            [[np.float16, 0, (10)], [np.float16, 0, ()]],
            [[np.float16, 0, (4, 4)], [np.float16, 0, (4, 1)]],
            [[np.float16, 0, (3, 3, 3)], [np.float16, 0, (3, 3, 1)]],
            [[np.float16, 0, (4, 4, 4, 4)], [np.float16, 0, (4, 4, 4, 4)]],
            [[np.float16, 0, (5, 5, 5, 5, 5)], [np.float16, 0, (5, 5, 5, 5, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item[1], 0, 1)
            torch.manual_seed(123)
            npu_output1 = self.npu_op_exec(npu_input1, npu_input2)
            torch.manual_seed(123)
            npu_output2 = self.npu_op_exec(npu_input1, npu_input2)
            self.assertRtolEqual(npu_output1, npu_output2)


if __name__ == "__main__":
    run_tests()

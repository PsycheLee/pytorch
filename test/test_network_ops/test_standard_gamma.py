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


class TestStandardGamma(TestCase):
    
    def cpu_op_exec(self, cpu_input):
        output = torch._standard_gamma(cpu_input)
        output = output.numpy()
        return output

    def npu_op_exec(self, npu_input):
        output = torch._standard_gamma(npu_input)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_standard_gamma_shape_format_double(self):
        test_cases = [
            [[np.float64, 0, (4, 1, 2)], 2],
            [[np.float64, 0, (10, 256, 256)], 5],
            [[np.float64, 0, (10, 256, 256)], [2]],
            [[np.float64, 0, (20, 12, 6)], [4]]
        ]
        for item in test_cases:
            cpu_input, npu_input = create_common_tensor(item[0], 0.1, 100)

            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)

    def test_standard_gamma_shape_format_fp32(self):
        test_cases = [
            [[np.float32, 3, (2, 2, 3)], 0.4],
            [[np.float32, 0, (2, 1, 1)], 4],
            [[np.float32, 0, (4, 1, 2)], 2],
            [[np.float32, 0, (1, 1, 1)], 1],
            [[np.float32, 3, (2, 2, 3)], [1]],
            [[np.float32, 0, (2, 1, 1)], [4]],
            [[np.float32, 0, (20, 12, 6)], [5]]
        ]
        for item in test_cases:
            cpu_input, npu_input = create_common_tensor(item[0], 0.1, 100)

            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)

    def sample_seed(self, weight, num_samples):
        for replacement in [True, False]:
            torch.manual_seed(123)
            out1 = torch.multinomial(weight, num_samples, replacement)
            torch.manual_seed(123)
            out2 = torch.multinomial(weight, num_samples, replacement)

    def test_seed(self):
        seed = torch.manual_seed(123)
        shape_format = [
            [[np.float32, 0, 20], seed],
            [[np.float32, 0, 50], seed],
            [[np.float32, 0, (5, 20)], seed],
            [[np.float32, 0, (5, 50)], seed]
        ]

        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0.1, 100)
            out1 = torch._standard_gamma(cpu_input1, item[1])
            out2 = torch._standard_gamma(npu_input1, item[1])
            self.assertRtolEqual(out1.cpu(), out2.cpu())


if __name__ == "__main__":
    run_tests()

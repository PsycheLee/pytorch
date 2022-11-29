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
from torch.distributions import Dirichlet

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor

class TestSampleDirichlet(TestCase):

    def cpu_op_exec(self, input1):

        m = Dirichlet(input1)
        output = m.sample()
        print("CPU Result:", output)
        output = output.numpy()
        
        return output


    def npu_op_exec(self, input1):

        input1 = input1.to("npu")
        m = Dirichlet(input1)
        output = m.sample()
        print("NPU Result:", output)
        output = output.to("cpu")
        output = output.numpy()
        return output


    def cpu_op_seed_exec(self, input1, seed):
        m = Dirichlet(input1, validate_args = seed)
        output = m.sample()
        output = output.numpy()

        return output


    def npu_op_seed_exec(self, input1, seed):

        input1 = input1.to("npu")
        m = Dirichlet(input1, validate_args = seed)
        output = m.sample()
        output = output.to("cpu")
        output = output.numpy()

        return output


    def test_sample_dirichlet_shape_format(self, device="npu"):

        shape_format = [
               [ [np.float32, 0, (1, 6, 4)], [np.float32, 0, (1, 4, 8)], [np.float32, 0, (1, 6, 8)]],
               [ [np.float32, 3, (2, 4, 5)], [np.float32, 3, (2, 5, 10)],  [np.float32, 3, (2, 4, 10)]]
               ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 1, 100)
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)
            self.assertRtolEqual(cpu_output, cpu_output)


    def test_sample_dirichlet_shape_format_fp16(self, device="npu"):

        shape_format = [
               [ [np.float16, 0, (1, 6, 4)]],
               [ [np.float16, 3, (2, 4, 5)]]
               ]

        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 1, 100)
            cpu_input = cpu_input.to(torch.float32)
            npu_input = npu_input.to(torch.float32)
            cpu_output = self.cpu_op_seed_exec(cpu_input, 2)
            npu_output = self.npu_op_seed_exec(npu_input, 2)
            print("cput result is", cpu_output)
            print("nput result is", npu_output)
            self.assertRtolEqual(cpu_output, cpu_output)
        

if __name__ == "__main__":
    run_tests()  

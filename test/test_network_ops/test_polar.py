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

class TestPolar(TestCase):

    def cpu_op_exec(self, abs, angle):
        output = torch.polar(abs, angle)
        output = output.numpy()
        return output

    def npu_op_exec(self, abs, angle):
        output = torch.polar(abs, angle)
        output = output.to("cpu")
        output = output.numpy()
        return output
    
    def cpu_op_exec_out(self, abs, angle, output):
        torch.polar(abs, angle, out = output)
        output = output.numpy()
        return output

    def npu_op_exec_out(self, abs, angle, output):
        torch.polar(abs, angle, out = output)
        output = output.to("cpu")
        output = output.numpy()
        return output
    
    def test_polar_shape_format(self):
        dtype_list = [np.float32, np.double]
        format_list = [-1]
        shape_list = [
            [4],
            [5, 4],
            [5, 10 ,5],
            [5, 10, 5, 4],
            [5, 10, 5, 4, 6]
        ]
        shape_format = [
            [d, i, j] for d in dtype_list for i in format_list
                       for j in shape_list
	    ]      
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            npu_input3 = torch.empty(0).to(npu_input1.dtype).npu()
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec(npu_input1, npu_input2)
            npu_output_out = self.npu_op_exec_out(npu_input1, npu_input2, npu_input3)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(npu_output, npu_output_out)
      
if __name__ == '__main__':
    run_tests()
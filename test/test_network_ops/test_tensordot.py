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


class TestTensorDot(TestCase):

    def creat_commom_tensor(self, min1, max1, shape, dtype): 
        input1 = np.random.uniform(min1, max1, shape).astype(dtype)
        npu_input1 = torch.from_numpy(input1) 
        
        return npu_input1

    def cpu_op_exec(self, input1, input2, x1_indices, x2_indices):
        output = torch.tensordot(input1, input2, [x1_indices, x2_indices])
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, input2, x1_indices, x2_indices):
        input1 = input1.to("npu") 
        input2 = input2.to("npu") 
        output = torch.tensordot(input1, input2, [x1_indices, x2_indices])
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_tensordot_common_shape_format(self):
        shapes = [
            [[3, 4], [4, 5]],
            [[3, 4, 5], [4, 3, 2]],
            [[3, 4, 5, 5], [4, 3, 2, 5]],
            [[3, 4, 5, 5, 2], [4, 3, 2, 5, 4]]
        ]
        dims = [
            [[1], [0]],
            [[1, 0], [0, 1]],
            [[1, 0, 2], [0, 1, 3]],
            [[1, 0, 2], [0, 1, 3]]
        ]
        for i in range(len(shapes)):
            input1 = self.creat_commom_tensor(1, 100, shapes[i][0], np.int32)
            input2 = self.creat_commom_tensor(1, 100, shapes[i][1], np.int32)
            cpu_output = self.cpu_op_exec(input1, input2, dims[i][0], dims[i][1])
            npu_output = self.npu_op_exec(input1, input2, dims[i][0], dims[i][1])
            self.assertRtolEqual(cpu_output, npu_output)
        
        for i in range(len(shapes)):
            input1 = self.creat_commom_tensor(1, 100, shapes[i][0], np.float32)
            input2 = self.creat_commom_tensor(1, 100, shapes[i][1], np.float32)
            cpu_output = self.cpu_op_exec(input1, input2, dims[i][0], dims[i][1])
            npu_output = self.npu_op_exec(input1, input2, dims[i][0], dims[i][1])
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()

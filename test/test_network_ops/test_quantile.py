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


class TestQuantile(TestCase):

    def cpu_op_exec(self,input1,q, dim,keepdim):
        output = torch.quantile(input1,q, dim,keepdim)
        output = output.numpy()
        return output

    def npu_op_exec(self,input1,q, dim,keepdim):
        output = torch.quantile(input1,q, dim,keepdim)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_fp16_exec(self,input1, dim):
        input1 = input1.to(torch.float32)
        output = torch.logcumsumexp(input1, dim)
        output = output.numpy()
        output = output.astype(np.float16)
        return output

    def npu_op_exec_out(self,input1, input2, dim):
        torch.logcumsumexp(input1, dim, out=input2)
        output = input2.to("cpu")
        output = output.numpy()
        return output

    def test_quantile_common_shape_format(self, device="npu"):
        shape_format = [
            [[np.float64, 0, (1, 2, 3, 4)]],
            [[np.float64, 0, (2, 3, 4)]],
            [[np.float64, 0, (3, 4)]],
            [[np.float64, 0, (1, 2, 3, 4)]],
            [[np.float64, 0, (2, 3, 4)]],
            [[np.float64, 0, (3, 4)]],
        ]
        q = torch.tensor([0,0.5,1.0], dtype=torch.float64)

        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 4)
            dim = 0
            cpu_output = self.cpu_op_exec(cpu_input1,q, dim,True)
            npu_output = self.npu_op_exec(cpu_input1,q, dim,True)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 4)
            dim = 0
            cpu_output = self.cpu_op_exec(cpu_input1,q, dim,False)
            npu_output = self.npu_op_exec(cpu_input1,q, dim,False)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_quantile_scalar_common_shape_format(self, device="npu"):
        shape_format = [
            [[np.float32, 0, (1, 2, 3, 4)]],
            [[np.float32, 0, (2, 3, 4)]],
            [[np.float32, 0, (3, 4)]],
            [[np.float32, 0, (1, 2, 3, 4)]],
            [[np.float32, 0, (2, 3, 4)]],
            [[np.float32, 0, (3, 4)]],
        ]
        q = 0.5

        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 4)
            dim = 0
            cpu_output = self.cpu_op_exec(cpu_input1,q, dim,True)
            npu_output = self.npu_op_exec(cpu_input1,q, dim,True)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 4)
            dim = 0
            cpu_output = self.cpu_op_exec(cpu_input1,q, dim,False)
            npu_output = self.npu_op_exec(cpu_input1,q, dim,False)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()

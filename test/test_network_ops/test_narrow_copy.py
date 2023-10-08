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


class TestNarrowCopy(TestCase):

    def cpu_op_exec(self,input1,dim,start,length):
        output = input1.narrow_copy(dim,start,length)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec(self,input1,dim,start,length):
        output = input1.narrow_copy(dim,start,length)
        output = output.to("cpu")
        output = output.numpy()
        return output
        
    def test_narrow_copy_shape_format_fp16(self,device="npu"):
        format_list = [0, 3]
        shape_list = [(1, 6, 4), (2, 4, 5)]
        shape_format = [
            [np.float16, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            cpu_input = cpu_input.to(torch.float32)
            npu_input = npu_input.to(torch.float32)
            dim = 0
            start = 0
            length = 1
            cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
            npu_output = self.npu_op_exec(npu_input,dim,start,length)
            self.assertRtolEqual(cpu_output,npu_output)
            
    def test_narrow_copy_shape_format_fp32(self,device="npu"):
        format_list = [0, 3]
        shape_list = [(1, 6, 4), (1, 4, 8), (1, 6, 8),
                      (2, 4, 5), (2, 5, 10), (2, 4, 10)]
        shape_format = [
            [np.float32, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            cpu_input = cpu_input.to(torch.float32)
            npu_input = npu_input.to(torch.float32)
            dim=0
            start=0
            length=1
            cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
            npu_output = self.npu_op_exec(npu_input,dim,start,length)
            self.assertRtolEqual(cpu_output,npu_output)

    def test_narrow_copy_2d(self,device="npu"):
        cpu_input = torch.randn(2,3)
        npu_input = cpu_input.to("npu")
        dim = 0
        start=1
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
         
    def test_narrow_copy_3d(self,device="npu"):
        cpu_input = torch.randn(2,3,4)
        npu_input = cpu_input.to("npu")
        dim = 0
        start=1
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
        
    def test_narrow_copy_4d(self,device="npu"):
        cpu_input = torch.randn(2,3,4,5)
        npu_input = cpu_input.to("npu")
        dim = 1
        start=1
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
        
    def test_narrow_copy_5d(self,device="npu"):
        cpu_input = torch.randn(2,2,5,6,3)
        npu_input = cpu_input.to("npu")
        dim = 1
        start=1
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
        

if __name__ == "__main__":
    run_tests()
    
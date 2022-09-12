<<<<<<< HEAD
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


=======
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor

class TestNarrowCopy(TestCase):

    def cpu_op_exec(self,input1,dim,start,length):
<<<<<<< HEAD
        output = input1.narrow_copy(dim,start,length)
        output = output.numpy()
        return output

    def npu_op_exec(self,input1,dim,start,length):
        input1 = input1.to("npu")
        output = input1.narrow_copy(dim,start,length)
=======
        output = torch.narrow_copy(input1,dim,start,length)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1,dim,start,length):
        output = torch.narrow_copy(input1,dim,start,length)
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
        output = output.to("cpu")
        output = output.numpy()
        return output
        
    def create_shape_format16(self):
        format_list = [0, 3]
        dtype_list = [np.float16]
        shape_list = [(1, 6, 4), (2, 4, 5)]

        shape_format = [[i,j, k]
                        for i in dtype_list for j in format_list for k in shape_list]
        return shape_format


    def create_shape_format32(self):
        format_list1 = [0, 3]
        dtype_list1 = [np.float32]
        shape_list1 = [(1, 6, 4), (1, 4, 8), (1, 6, 8),
                      (2, 4, 5), (2, 5, 10), (2, 4, 10)]

        shape_format1 = [[i,j,k]
                        for i in dtype_list1 for j in format_list1 for k in shape_list1 ]
        return shape_format1          
        
<<<<<<< HEAD
    def test_narrow_copy_shape_format_fp16(self,device="npu"):
=======
    def test_narrow_copy_shape_format_fp16(self):
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
        def cpu_op_exec_fp16(input1,dim,start,length):
            input1 = input1.to(torch.float32)
            cpu_output = cpu_op_exec_fp16(cpu_input,dim,start,length)
            output = output.numpy()
            output = output.astype(np.float16)
            return output

        for item in self.create_shape_format16():
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            dim=1
            start=1
            length=0
            cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
            npu_output = self.npu_op_exec(npu_input,dim,start,length)
            self.assertRtolEqual(cpu_output, npu_output)
        
<<<<<<< HEAD
    def test_narrow_copy_shape_format_fp32(self,device="npu"):
=======
    def test_narrow_copy_shape_format_fp32(self):
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
        def cpu_op_exec_fp32(input1,dim,start,length):
            input1 = input1.to(torch.float32)
            cpu_output = cpu_op_exec_fp16(cpu_input,dim,start,length)
            output = output.numpy()
            output = output.astype(np.float16)
            return output
            
        for item in self.create_shape_format32():
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            dim=0
            start=0
            length=1
            cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
            npu_output = self.npu_op_exec(npu_input,dim,start,length)
            self.assertRtolEqual(cpu_output, npu_output)

<<<<<<< HEAD
    def test_narrow_copy_2d(self,device="npu"):
=======
    def test_narrow_copy_2d(self):
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
        cpu_input = torch.randn(2,3)
        npu_input = cpu_input.npu()
        dim = 0
        start=1
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
         
<<<<<<< HEAD
    def test_narrow_copy_3d(self,device="npu"):
=======
    def test_narrow_copy_3d(self):
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
        cpu_input = torch.randn(2,3,4)
        npu_input = cpu_input.npu()
        dim = 0
        start=1
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
        
<<<<<<< HEAD
    def test_narrow_copy_4d(self,device="npu"):
=======
    def test_narrow_copy_4d(self):
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
        cpu_input = torch.randn(2,3,4,5)
        npu_input = cpu_input.npu()
        dim = 2
        start=1
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
        
<<<<<<< HEAD
    def test_narrow_copy_5d(self,device="npu"):
=======
    def test_narrow_copy_5d(self):
>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049
        cpu_input = torch.randn(2,2,5,6,3)
        npu_input = cpu_input.npu()
        dim = 2
        start=2
        length=1
        cpu_output = self.cpu_op_exec(cpu_input,dim,start,length)
        npu_output = self.npu_op_exec(npu_input,dim,start,length)
        self.assertRtolEqual(cpu_output, npu_output)
        

<<<<<<< HEAD
=======
 

>>>>>>> 0b7d1fa214e75f4f659b1deab4d14b57af4b0049

if __name__ == "__main__":
    run_tests()
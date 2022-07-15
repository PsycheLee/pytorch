# Copyright (c) 2022 Huawei Technologies Co., Ltd
# All rights reserved.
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

import copy
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


class TestRelu(TestCase):
    def generate_data(self, min_d, max_d, shape, dtype):
        input1 = np.random.uniform(min_d, max_d, shape).astype(dtype)
         #can't convert np.uint16 to pytoch tensor, so convert np.uint16 to np.int32 first
        if input1.dtype == np.uint16:
            input1 = input1.astype(np.int32)
            
        #modify from numpy.ndarray to torch.tensor
        npu_input1 = torch.from_numpy(input1)
        return npu_input1

    def cpu_op_exec(self, input1):
        output = torch.nn.functional.relu(input1)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1):
        input1_npu = input1.to('npu')
        output = torch.nn.functional.relu(input1_npu)
        output = output.to("cpu")
        output = output.numpy()
        return output    

    def cpu_op_exec_fp16(self, input1):
        input1 = input1.to(torch.float32)
        output = torch.nn.functional.relu(input1)
        output = output.numpy()
        output = output.astype(np.float16)
        return output
            
    def npu_op_exec_fp16(self, input1):
        input1 = input1.to(torch.float32).to('npu')
        output = torch.nn.functional.relu(input1)
        output = output.to("cpu")
        output = output.numpy().astype(np.float16)
        return output 
        
    def test_relu_float32_1(self, device="npu"):
        input1 = self.generate_data(0, 100, (4,3), np.float32)
        cpu_input1 = copy.deepcopy(input1)
        cpu_output = self.cpu_op_exec(cpu_input1)
        npu_output = self.npu_op_exec(input1)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_relu_float32_2(self, device="npu"):
        input1 = self.generate_data(0, 1000, (4,3), np.float32)
        cpu_input1 = copy.deepcopy(input1)
        cpu_output = self.cpu_op_exec(cpu_input1)
        npu_output = self.npu_op_exec(input1)
        self.assertRtolEqual(cpu_output, npu_output) 
                
    def test_relu_float16_1(self, device="npu"):
        npu_input1 = self.generate_data(0, 100, (5,3), np.float16)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)  

    def test_relu_float16_2(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (5,3), np.float16)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)  

    def test_relu_float16_3(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.float16)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)   
    
    def test_relu_float64(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.float64)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)   

    def test_relu_int8(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.int8)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)  

    def test_relu_int16(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.int16)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output) 
    
    def test_relu_int32(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.int32)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)
    
    def test_relu_int64(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.int64)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_relu_uint8(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.uint8)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_relu_uint16(self, device="npu"):
        npu_input1 = self.generate_data(0, 1000, (3,3), np.uint16)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_op_exec_fp16(cpu_input1)
        npu_output = self.npu_op_exec_fp16(npu_input1)
        self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()
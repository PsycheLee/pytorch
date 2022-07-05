# Copyright (c) 2020, Huawei Technologies.All rights reserved.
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

class TestNuclearNorm(TestCase):
    def nuclear_norm_output_size(self, data, dimVal, keepdimVal):
        output_size = list(data.size())
        for i in dimVal:
          if i < 0:
            i = i + data.dim()
        sorted_dimval = sorted(dimVal,reverse=True)
        for i in sorted_dimval:
          if i < data.dim() and keepdimVal:
            output_size[i] = 1
          if  i < data.dim() and not keepdimVal:
            output_size.pop(i)  
        return output_size
        
    def cpu_out_exec(self, data, dimVal, keepdimVal):
        output_size = self.nuclear_norm_output_size(data, dimVal, keepdimVal)
        cpu_output = torch.randn(output_size)
        torch.norm(data, p='nuc', dim = dimVal, keepdim = keepdimVal, out=cpu_output)
        return cpu_output.numpy()
    
    def npu_out_exec(self, data, dimVal, keepdimVal):
        output_size = self.nuclear_norm_output_size(data, dimVal, keepdimVal)
        npu_output = torch.randn(output_size).npu()
        torch.norm(data, p='nuc', dim = dimVal, keepdim=keepdimVal, out=npu_output)
        return npu_output.cpu().numpy()
    
    def nuclear_norm_test(self, item):
        cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
        cpu_out = self.cpu_out_exec(cpu_input, [1,2], True)
        npu_out = self.npu_out_exec(npu_input, [1,2], True)
        self.assertRtolEqual(cpu_out, npu_out)
        
        cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
        cpu_out = self.cpu_out_exec(cpu_input, [1,2], False)
        npu_out = self.npu_out_exec(npu_input, [1,2], False)
        self.assertRtolEqual(cpu_out, npu_out)
        
        cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
        cpu_out = self.cpu_out_exec(cpu_input, [0,2], True)
        npu_out = self.npu_out_exec(npu_input, [0,2], True)
        self.assertRtolEqual(cpu_out, npu_out)
        
        cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
        cpu_out = self.cpu_out_exec(cpu_input, [0,2], False)
        npu_out = self.npu_out_exec(npu_input, [0,2], False)
        self.assertRtolEqual(cpu_out, npu_out)

    def test_nuclear_norm(self):
        shape_format = [
                        [[np.float32, 0, (6, 6, 6, 6)]],
                        ]

        for item in shape_format:
            # nuclear_norm_test
            self.nuclear_norm_test(item)
    
    def nuclear_norm_output_size_without_dim(self, data, keepdimVal):
        output_size = list(data.size())
        if keepdimVal:
            output_size = [1, 1]
        if not keepdimVal:
            output_size = [1]
        return output_size
    
    def cpu_out_without_dim_exec(self, data, keepdimVal):
        output_size = self.nuclear_norm_output_size_without_dim(data, keepdimVal)
        cpu_output = torch.randn(output_size)
        torch.norm(data, p='nuc', keepdim = keepdimVal, out=cpu_output)
        return cpu_output.numpy()
    
    def npu_out_without_dim_exec(self, data, keepdimVal):
        output_size = self.nuclear_norm_output_size_without_dim(data, keepdimVal)
        npu_output = torch.randn(output_size).npu()
        torch.norm(data, p='nuc', keepdim=keepdimVal, out=npu_output)
        return npu_output.cpu().numpy()
    
    def nuclear_norm_without_dim_test(self, item):
        cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
        cpu_out = self.cpu_out_without_dim_exec(cpu_input, True)
        npu_out = self.npu_out_without_dim_exec(npu_input, True)
        self.assertRtolEqual(cpu_out, npu_out)
        
        cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
        cpu_out = self.cpu_out_without_dim_exec(cpu_input, False)
        npu_out = self.npu_out_without_dim_exec(npu_input, False)
        self.assertRtolEqual(cpu_out, npu_out)

    def test_nuclear_norm_without_dim(self):
        shape_format = [
                        [[np.float32, 0, (6, 6)]],
                        ]

        for item in shape_format:
            # nuclear_norm_without_dim_test
            self.nuclear_norm_without_dim_test(item)


if __name__ == "__main__":
    run_tests()
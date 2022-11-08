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

class TestNanSum(TestCase):
    def generate_data(self, min_d, max_d, shape, dtype):
        input_x = np.random.uniform(min_d, max_d, shape).astype(dtype)
        input_data = torch.from_numpy(input_x)
        return input_data

    def cpu_op_exec(self, input1):
        output = torch.nansum(input1)
        output = output.numpy()
        return output
                  
    def npu_op_exec(self, input1):
        output = torch.nansum(input1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec_with_dtype(self, input1, dstype):
        output = torch.nansum(input1, dtype=dstype)
        output = output.numpy()
        return output
                  
    def npu_op_exec_with_dtype(self, input1, dstype):
        output = torch.nansum(input1, dtype=dstype)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec_dim(self, input1, dim, dtype):
        output = torch.nansum(input1, dim, keepdim=True, dtype=dtype)
        output = output.numpy()
        return output
                  
    def npu_op_exec_dim(self, input1, dim, dtype):
        output = torch.nansum(input1, dim, keepdim=True, dtype=dtype)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_out_exec_dim(self, input1, dim, dtype):
        out = torch.tensor(0).to(dtype)
        output = torch.nansum(input1, dim, keepdim=True, dtype=dtype, out=out)
        output = output.numpy()
        return out.numpy()

    def npu_op_out_exec_dim(self, input1, dim, dtype):
        out = torch.tensor(0).to(dtype).npu()
        output = torch.nansum(input1, dim, keepdim=True, dtype=dtype, out=out)
        output = output.to("cpu")
        output = output.numpy()
        return out.to("cpu").numpy()

    # # nansum out
    def test_fp16_to_fp32_with_out_1d(self, device="npu"):
        shape = [2]
        cpu_input1 = self.generate_data(0, 10, shape, np.float16)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.float)
        npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)
    
    def test_fp16_with_out_2d(self, device="npu"):
        shape = [2, 3]
        cpu_input1 = self.generate_data(0, 10, shape, np.float16)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.float16)
        npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.float16)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp32_with_out_3d(self, device="npu"):
        shape = [2, 3, 4]
        cpu_input1 = self.generate_data(0, 10, shape, np.float)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.float)
        npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp32_with_out_4d(self, device="npu"):
        shape = [2, 3, 4, 5]
        cpu_input1 = self.generate_data(0, 10, shape, np.float)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.float)
        npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp16_with_out_5d(self, device="npu"):
        shape = [2, 3, 4, 5, 6]
        cpu_input1 = self.generate_data(0, 10, shape, np.float16)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.float16)
        npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.float16)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)
    
    # nansum dim
    def test_fp16_to_fp32_with_dim_1d(self, device="npu"):
        shape = [2]
        cpu_input1 = self.generate_data(0, 10, shape, np.float16)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.float)
        npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp16_to_fp32_with_dim_2d(self, device="npu"):
        shape = [2, 3]
        cpu_input1 = self.generate_data(0, 10, shape, np.float16)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.float)
        npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)
    
    def test_fp16_to_fp32_with_dim_3d(self, device="npu"):
        shape = [2, 3, 4]
        cpu_input1 = self.generate_data(0, 10, shape, np.float16)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.float)
        npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp16_to_fp32_with_dim_4d(self, device="npu"):
        shape = [2, 3, 4, 5]
        cpu_input1 = self.generate_data(0, 10, shape, np.float16)
        npu_input1 = cpu_input1.to(device)
        dim = np.random.randint(0, len(shape))
        cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.float)
        npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)
    
    # # convert dtype
    def test_fp16_to_fp32_1d(self, device="npu"):
        cpu_input1 = self.generate_data(0, 10, (2), np.float16)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp32_to_fp16_2d(self, device="npu"):
        cpu_input1 = self.generate_data(0, 10, (2, 4), np.float32)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float16)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float16)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp32_to_fp16_3d(self, device="npu"):
        cpu_input1 = self.generate_data(0, 10, (2, 4, 1), np.float32)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float16)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float16)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp16_to_fp32_4d(self, device="npu"):
        cpu_input1 = self.generate_data(0, 10, (2, 3, 4, 5), np.float)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fp16_to_fp32_5d(self, device="npu"):
        cpu_input1 = self.generate_data(0, 10, (2, 3, 4, 5, 6), np.float16)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    # # # int32
    def test_nansum_int32(self, device="npu"):
        cpu_input1 = self.generate_data(0, 10, (2, 4, 1), np.int32)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec(cpu_input1)
        npu_output = self.npu_op_exec(npu_input1)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    # # convert nan to zero
    def test_nansum_value_float16_to_float_nan(self, device="npu"):
        cpu_input1 = torch.tensor([np.nan, 2.0], dtype=torch.float16)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float32)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float32)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_nansum_value_half_nan(self, device="npu"):
        cpu_input1 = torch.tensor([float("nan"), float("nan")], dtype=torch.float16)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float16)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float16)
        cpu_output = cpu_output.astype(npu_output.dtype)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_nansum_value_half_nan_to_float(self, device="npu"):
        cpu_input1 = torch.tensor([float("nan"), 2], dtype=torch.float32)
        npu_input1 = cpu_input1.to(device)
        cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float32)
        npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float32)
        cpu_output = cpu_output.astype(npu_output.dtype)  
        self.assertRtolEqual(cpu_output, npu_output)

if __name__ == "__main__":
    run_tests()

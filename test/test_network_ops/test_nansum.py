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

    def test_fp16_with_1d(self, device="npu"):
        shape_format = [
                [[np.float16, -1, (3,)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input1)
            npu_output = self.npu_op_exec(npu_input1)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
    
    def test_bool_with_out_2d(self, device="npu"):
        shape_format = [
                [[np.bool_, -1, (3, 4)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
          
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.bool)
            npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.bool)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_bool_to_int64_with_out_2d(self, device="npu"):
        shape_format = [
                [[np.bool_, -1, (3, 4)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
          
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.int64)
            npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.int64)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_int32_to_fp32_with_out_3d(self, device="npu"):
        shape_format = [
                [[np.int32, -1, (3, 4, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.float32)
            npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.float32)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_fp16_to_fp32_with_out_4d(self, device="npu"):
        shape_format = [
                [[np.float16, -1, (1, 2, 3, 4)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.float32)
            npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.float32)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_int32_to_int64_with_out_5d(self, device="npu"):
        shape_format = [
                [[np.int32, -1, (1, 2, 3, 4, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_out_exec_dim(cpu_input1, dim, torch.int64)
            npu_output = self.npu_op_out_exec_dim(npu_input1, dim, torch.int64)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
    
    def test_fp16_to_fp32_1d(self, device="npu"):
        shape_format = [
                [[np.float16, -1, (3,)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.float)
            npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.float)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_int8_to_int16_2d(self, device="npu"):
        shape_format = [
                [[np.int8, -1, (3, 4)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.int16)
            npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.int16)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_int8_3d(self, device="npu"):
        shape_format = [
                [[np.int8, -1, (1, 2, 3)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.int8)
            npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.int8)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_int64_4d(self, device="npu"):
        shape_format = [
                [[np.int64, -1, (2, 3, 4, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.int64)
            npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.int64)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_uint8_5d(self, device="npu"):
        shape_format = [
                [[np.uint8, -1, (1, 2, 3, 4, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 10)
            cpu_output = self.cpu_op_exec_with_dtype(cpu_input1, torch.uint8)
            npu_output = self.npu_op_exec_with_dtype(npu_input1, torch.uint8)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    # # # int32
    def test_int32_2d(self, device="npu"):
        format_list = [0,]
        shape_format = [
            [np.int32, i, [3, 2]] for i in format_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -10, 10)
            cpu_output = self.cpu_op_exec(cpu_input1)
            npu_output = self.npu_op_exec(npu_input1)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    # # nansum dim
    def test_uint8_with_dim_1d(self, device="npu"):
        shape_format = [
                [[np.uint8, -1, (3,)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.uint8)
            npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.uint8)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_int8_with_dim_2d(self, device="npu"):
        shape_format = [
                [[np.int8, -1, (3, 4)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.int8)
            npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.int8)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
    
    def test_int16_with_dim_3d(self, device="npu"):
        shape_format = [
                [[np.int16, -1, (3, 4, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.int16)
            npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.int16)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_int64_with_dim_4d(self, device="npu"):
        shape_format = [
                [[np.int64, -1, (2, 3, 4, 5)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -10, 10)
            dim = np.random.randint(0, len(item[0][2]))
            cpu_output = self.cpu_op_exec_dim(cpu_input1, dim, torch.int64)
            npu_output = self.npu_op_exec_dim(npu_input1, dim, torch.int64)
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


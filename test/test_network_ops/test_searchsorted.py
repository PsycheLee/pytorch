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


class TestSearchSorted(TestCase):
    def cpu_op_exec1(self, sorted_sequence, values):
        output = torch.searchsorted(sorted_sequence, values)
        output = output.numpy()
        return output

    def npu_op_exec1(self, sorted_sequence, values):
        output = torch.searchsorted(sorted_sequence, values)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec2(self, sorted_sequence, values):
        output = torch.searchsorted(sorted_sequence, values, out_int32=True, right=True)
        output = output.numpy()
        return output

    def npu_op_exec2(self, sorted_sequence, values):
        output = torch.searchsorted(sorted_sequence, values, out_int32=True, right=True)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_out1(self, sorted_sequence, values, input1):
        output = input1
        torch.searchsorted(sorted_sequence, values, out=output)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_out2(self, sorted_sequence, values, input1):
        output = input1
        torch.searchsorted(sorted_sequence, values, out_int32=True, right = True, out=output)
        output = output.to("cpu")
        output = output.numpy()
        return output    


    def search_sorted_out_result1(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            cpu_input3, npu_input3 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            if npu_input1.dtype == torch.float16:
                npu_input1 = npu_input1.to(torch.float32)
            if cpu_input2.dtype == torch.float16:
                cpu_input2 = cpu_input2.to(torch.float32)
            if npu_input2.dtype == torch.float16:
                npu_input2 = npu_input2.to(torch.float32)
            npu_input3 = npu_input3.to(torch.int64)           
            cpu_output = self.cpu_op_exec1(cpu_input1, cpu_input2)
            npu_output_out = self.npu_op_exec_out1(npu_input1, npu_input2, npu_input3)
            cpu_output = cpu_output.astype(npu_output_out.dtype)
            self.assertRtolEqual(cpu_output, npu_output_out)


    def search_sorted_out_result2(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            cpu_input3, npu_input3 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            if npu_input1.dtype == torch.float16:
                npu_input1 = npu_input1.to(torch.float32)
            if cpu_input2.dtype == torch.float16:
                cpu_input2 = cpu_input2.to(torch.float32)
            if npu_input2.dtype == torch.float16:
                npu_input2 = npu_input2.to(torch.float32)
            npu_input3 = npu_input3.to(torch.int32)     
            cpu_output = self.cpu_op_exec2(cpu_input1, cpu_input2)
            npu_output_out = self.npu_op_exec_out2(npu_input1, npu_input2, npu_input3)
            cpu_output = cpu_output.astype(npu_output_out.dtype)
            self.assertRtolEqual(cpu_output, npu_output_out)


    def search_sorted_result1(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)            
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            if npu_input1.dtype == torch.float16:
                npu_input1 = npu_input1.to(torch.float32)
            if cpu_input2.dtype == torch.float16:
                cpu_input2 = cpu_input2.to(torch.float32)
            if npu_input2.dtype == torch.float16:
                npu_input2 = npu_input2.to(torch.float32)            
            cpu_output = self.cpu_op_exec1(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec1(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)


    def search_sorted_result2(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)            
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            if npu_input1.dtype == torch.float16:
                npu_input1 = npu_input1.to(torch.float32)
            if cpu_input2.dtype == torch.float16:
                cpu_input2 = cpu_input2.to(torch.float32)
            if npu_input2.dtype == torch.float16:
                npu_input2 = npu_input2.to(torch.float32)            
            cpu_output = self.cpu_op_exec2(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec2(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)


    def search_sorted_scalar1(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            if npu_input1.dtype == torch.float16:
                npu_input1 = npu_input1.to(torch.float32)
            for scalar in range(100):
                cpu_output = self.cpu_op_exec1(cpu_input1, scalar)
                npu_output = self.npu_op_exec1(npu_input1, scalar)
                cpu_output = cpu_output.astype(npu_output.dtype)
                self.assertRtolEqual(cpu_output, npu_output)     


    def search_sorted_scalar2(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            if npu_input1.dtype == torch.float16:
                npu_input1 = npu_input1.to(torch.float32)
            for scalar in range(100):
                cpu_output = self.cpu_op_exec2(cpu_input1, scalar)
                npu_output = self.npu_op_exec2(npu_input1, scalar)
                cpu_output = cpu_output.astype(npu_output.dtype)
                self.assertRtolEqual(cpu_output, npu_output)     


    def test_search_sorted_out_result(self, device="npu"):
        shape_format = [
            [np.float16, -1, [128, 116, 14, 14]],
            [np.float16, 0, [128, 58, 28, 28]],
            [np.float16, 0, [128, 3, 224, 224]],
            [np.float16, -1, [128, 116, 14, 14]],
            [np.float32, 0, [256, 128, 7, 7]],
            [np.float32, 0, [256, 3, 224, 224]],
            [np.float32, -1, [2, 3, 3, 3]],
            [np.float32, -1, [128, 232, 7, 7]]
        ]
        self.search_sorted_out_result1(shape_format)
        self.search_sorted_out_result2(shape_format)

    def test_search_sorted_shape_format_fp16_1d(self, device="npu"):
        format_list = [-1, 0, 3]
        shape_format = [[np.float16, i, [16]] for i in format_list]
        self.search_sorted_result1(shape_format)
        self.search_sorted_scalar1(shape_format)

    def test_search_sorted_shape_format_fp32_1d(self, device="npu"):
        format_list = [-1, 0, 3]
        shape_format = [[np.float32, i, [16]] for i in format_list]
        self.search_sorted_result1(shape_format)
        self.search_sorted_scalar2(shape_format)

    def test_search_sorted_shape_format_int64_1d(self, device="npu"):
        format_list = [-1, 0, 3]
        shape_format = [[np.int64, i, [16]] for i in format_list]
        self.search_sorted_result1(shape_format)
        self.search_sorted_scalar1(shape_format)

    def test_search_sorted_shape_format_fp16_2d(self, device="npu"):
        format_list = [-1, 0, 3, 29]
        shape_format = [[np.float16, i, [16, 32]] for i in format_list]
        self.search_sorted_result2(shape_format)

    def test_search_sorted_shape_format_fp32_2d(self, device="npu"):
        format_list = [-1, 0, 3, 29]
        shape_format = [[np.float32, i, [16, 32]] for i in format_list]
        self.search_sorted_result2(shape_format)

    def test_search_sorted_shape_format_int32_2d(self, device="npu"):
        format_list = [-1, 0, 3, 29]
        shape_format = [[np.int32, i, [16, 32]] for i in format_list]
        self.search_sorted_result2(shape_format)

    def test_search_sorted_shape_format_fp16_3d(self, device="npu"):
        format_list = [-1, 0, 3, 29]
        shape_format = [[np.float16, i, [16, 32, 64]] for i in format_list]
        self.search_sorted_result1(shape_format)

    def test_search_sorted_shape_format_fp32_3d(self, device="npu"):
        format_list = [-1, 0, 3, 29]
        shape_format = [[np.float32, i, [16, 32, 64]] for i in format_list]
        self.search_sorted_result1(shape_format)

    def test_search_sorted_shape_format_fp16_4d(self, device="npu"):
        format_list = [-1, 0, 3, 29]
        shape_format = [[np.float16, i, [16, 32, 64, 128]] for i in format_list]
        self.search_sorted_result2(shape_format)

    def test_search_sorted_shape_format_fp32_4d(self, device="npu"):
        format_list = [-1, 0, 3, 29]
        shape_format = [[np.float32, i, [16, 32, 64, 128]] for i in format_list]
        self.search_sorted_result2(shape_format)



if __name__ == "__main__":
    run_tests()
# Copyright (c) 2022, Huawei Technologies. All rights reserved.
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


class TestHypot(TestCase):

    def cpu_op_exec(self, input1, input2):
        output = torch.hypot(input1, input2)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, input2):
        output = torch.hypot(input1, input2)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec_out(self, input1, input2, input3):
        torch.hypot(input1, input2, out=input3)
        output = input3.numpy()
        return output

    def npu_op_exec_out(self, input1, input2, out1):
        torch.hypot(input1, input2, out=out1)
        output = out1.to("cpu")
        output = output.numpy()
        return output 

    def cpu_op_inplace_exec(self, input1, input2):
        input1.hypot_(input2)
        output = input1.numpy()
        return output

    def npu_op_inplace_exec(self, input1, input2):
        input1.hypot_(input2)
        output = input1.to("cpu")
        output = output.numpy()
        return output

    def hypot_out_result(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, -100, 100)
            if item[0] == np.float32:
                cpu_input3 = torch.randn(item[2]).float()
            elif item[0] == np.float64:
                cpu_input3 = torch.randn(item[2]).float()
            npu_input3 = cpu_input3.npu()
            cpu_output_out = self.cpu_op_exec_out(
                cpu_input1, cpu_input2, cpu_input3)
            npu_output_out = self.npu_op_exec_out(
                npu_input1, npu_input2, npu_input3)
            cpu_output_out = cpu_output_out.astype(npu_output_out.dtype)
            self.assertRtolEqual(cpu_output_out, npu_output_out)

    def test_hypot_out_float64(self):
        shape_list = [(3), (3, 2), (4, 3, 2), (5, 4, 3, 2)]
        shape_format = [[np.float64, 0, shp] for shp in shape_list]
        self.hypot_out_result(shape_format)

    def test_hypot_out_float32(self):
        shape_list = [(3), (3, 2), (4, 3, 2), (5, 4, 3, 2)]
        shape_format = [[np.float32, 0, shp] for shp in shape_list]
        self.hypot_out_result(shape_format)

    def test_hypot_out_float64_bcast(self):
        format1_list = [(1), (3), (2, 1, 3), (1, 3, 1, 1)]
        format2_list = [(3), (2, 3), (2, 7, 3), (2, 3, 3, 4, 5)]
        for i, j in zip(format1_list, format2_list):
            c3 = torch.randn(j)
            n3 = torch.randn(j).float().to('npu')
            c1, n1 = create_common_tensor([np.float64, 2, i], 0, 100)
            c2, n2 = create_common_tensor([np.float64, 2, j], 0, 100)
            cpu_output_out = self.cpu_op_exec_out(
                c1, c2, c3)
            npu_output_out = self.npu_op_exec_out(
                n1, n2, n3)
            cpu_output_out = cpu_output_out.astype(npu_output_out.dtype)
            self.assertRtolEqual(cpu_output_out, npu_output_out)

    def test_hypot_out_float32_bcast(self):
        format1_list = [(1), (3), (2, 1, 3), (1, 3, 1, 1)]
        format2_list = [(3), (2, 3), (2, 7, 3), (2, 3, 3, 4, 5)]
        for i, j in zip(format1_list, format2_list):
            c3 = torch.randn(j).float()
            n3 = torch.randn(j).float().to('npu')
            c1, n1 = create_common_tensor([np.float32, 2, i], 0, 100)
            c2, n2 = create_common_tensor([np.float32, 2, j], 0, 100)
            cpu_output_out = self.cpu_op_exec_out(
                c1, c2, c3)
            npu_output_out = self.npu_op_exec_out(
                n1, n2, n3)
            cpu_output_out = cpu_output_out.astype(npu_output_out.dtype)
            self.assertRtolEqual(cpu_output_out, npu_output_out)

    def hypot_result(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec(npu_input1, npu_input2)

            cpu_output_inp = self.cpu_op_inplace_exec(cpu_input1, cpu_input2)
            npu_output_inp = self.npu_op_inplace_exec(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)
            cpu_output_inp = cpu_output_inp.astype(npu_output_inp.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_output_inp, npu_output_inp)

    def test_hypot_float32_same_shape(self):
        shape_list = [(2), (2, 4), (2, 4, 8), (2, 4, 4, 3)]
        shape_format = [[np.float32, 2, j] for j in shape_list]
        self.hypot_result(shape_format)

    def test_hypot_float32_bcast(self):
        # For broadcast case, we don't need to test inplace operation.
        # Pytorch also doesn't support.
        format1_list = [(1), (2, 3), (2, 7), (2, 3, 1, 4)]
        format2_list = [(3), (1), (2, 1), (2, 1, 3, 5, 1)]
        for i, j in zip(format1_list, format2_list):
            c1, n1 = create_common_tensor([np.float32, 2, i], 0, 100)
            c2, n2 = create_common_tensor([np.float32, 2, j], 0, 100)
            cpu_output = self.cpu_op_exec(c1, c2)
            npu_output = self.npu_op_exec(n1, n2)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_hypot_float64_same_shape(self):
        shape_list = [(2), (2, 4), (2, 4, 8), (2, 4, 4, 3)]
        shape_format = [[np.float64, 2, j] for j in shape_list]
        self.hypot_result(shape_format)

    def test_hypot_float64_bcast(self):
        # For broadcast case, we don't need to test inplace operation.
        # Pytorch also doesn't support.
        format1_list = [(1), (2, 3), (2, 7), (2, 3, 1, 4)]
        format2_list = [(3), (1), (2, 1), (2, 1, 3, 5, 1)]
        for i, j in zip(format1_list, format2_list):
            c1, n1 = create_common_tensor([np.float64, 2, i], 0, 100)
            c2, n2 = create_common_tensor([np.float64, 2, j], 0, 100)
            cpu_output = self.cpu_op_exec(c1, c2)
            npu_output = self.npu_op_exec(n1, n2)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_hypot_mix_dtype(self):
        format_list = [(2, 3), (2, 7)]
        for i in format_list:
            c1, n1 = create_common_tensor([np.float32, 2, i], 0, 100)
            c2, n2 = create_common_tensor([np.float64, 2, i], 0, 100)
            cpu_output = self.cpu_op_exec(c1, c2)
            npu_output = self.npu_op_exec(n1, n2)
            cpu_output_inp = self.cpu_op_inplace_exec(c1, c2)
            npu_output_inp = self.npu_op_inplace_exec(n1, n2)
            c3, n3 = torch.randn(i).float(), torch.randn(i).float().to('npu')
            cpu_output_out = self.cpu_op_exec_out(c1, c2, c3)
            npu_output_out = self.npu_op_exec_out(n1, n2, n3)
            cpu_output = cpu_output.astype(npu_output.dtype)
            cpu_output_inp = cpu_output_inp.astype(npu_output_inp.dtype)
            cpu_output_out = cpu_output_out.astype(npu_output_out.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_output_inp, npu_output_inp)
            self.assertRtolEqual(cpu_output_out, npu_output_out)

    def test_hypot_mix_dtype_bcast(self):
        # Test without inplace
        format1_list = [(2, 1, 3), (1, 3, 1, 1)]
        format2_list = [(2, 7, 3), (2, 3, 3, 4, 5)]
        for i, j in zip(format1_list, format2_list):
            c1, n1 = create_common_tensor([np.float32, 2, i], 0, 100)
            c2, n2 = create_common_tensor([np.float64, 2, j], 0, 100)
            cpu_output = self.cpu_op_exec(c1, c2)
            npu_output = self.npu_op_exec(n1, n2)
            c3, n3 = torch.randn(j).float(), torch.randn(j).float().to('npu')
            cpu_output_out = self.cpu_op_exec_out(c1, c2, c3)
            npu_output_out = self.npu_op_exec_out(n1, n2, n3)
            cpu_output = cpu_output.astype(npu_output.dtype)
            cpu_output_out = cpu_output_out.astype(npu_output_out.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_output_out, npu_output_out)


if __name__ == "__main__":
    run_tests()

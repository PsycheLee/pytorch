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

from torch_npu.testing.testcase import TestCase, run_tests


class TestNanToNum(TestCase):

    def generate_data(self, min_d, max_d, shape, dtype):
        rand_data = np.random.uniform(min_d, max_d, size=shape)
        np.place(rand_data, rand_data>max_d * 0.8, float('inf'))
        np.place(rand_data, rand_data<min_d * 0.8, float('-inf'))
        mask = (rand_data > min_d * 0.1) == (rand_data < max_d * 0.1)
        rand_data[mask] = np.nan
        input_x = np.array(rand_data, dtype=dtype)
        npu_input = torch.from_numpy(input_x)
        return npu_input

    def cpu_op_exec(self, input_x):
        output = torch.nan_to_num(input_x)
        output = output.numpy()
        return output.astype(np.float32)

    def npu_op_exec(self, input_x):
        input1 = input_x.to("npu")
        output = torch.nan_to_num(input1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec_attrs(self, input_x, nan, posinf, neginf):
        output = torch.nan_to_num(input_x, nan, posinf, neginf)
        output = output.numpy()
        return output.astype(np.float32)

    def npu_op_exec_attrs(self, input_x, nan, posinf, neginf):
        input1 = input_x.to("npu")
        output = torch.nan_to_num(input1, nan, posinf, neginf)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_out(self, input_x, output_y):
        input_x = input_x.to("npu")
        output_y = output_y.to("npu")
        output_y = torch.nan_to_num(input_x, out=output_y)
        output_y = output_y.to("cpu")
        output_y = output_y.numpy()
        return output_y

    def npu_op_exec_inplace(self, input_x):
        input_x = input_x.to("npu")
        input_x.nan_to_num_()
        output = input_x.to("cpu")
        output = output.numpy()
        return output

    def max_inf_to_value(self, output):
        max_inf_mask = (output > 0) & np.isinf(output)
        output[max_inf_mask] = 100
        return output

    def min_inf_to_value(self, output):
        min_inf_mask = (output < 0) & np.isinf(output)
        output[min_inf_mask] = -100
        return output

    def test_nan_to_num_3_3(self):
        input_x1 = self.generate_data(-100, 100, (3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1)
        npu_output1 = self.npu_op_exec(input_x1)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_nan_to_num_3_3_3_3(self):
        input_x1 = self.generate_data(-100, 100, (3, 3, 3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1)
        npu_output1 = self.npu_op_exec(input_x1)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_nan_to_num_3_3_attrs(self):
        input_x1 = self.generate_data(-100, 100, (3, 3), np.float32)
        nan = 10
        posinf = 100
        neginf = -100
        cpu_output1 = self.cpu_op_exec_attrs(input_x1, nan, posinf, neginf)
        npu_output1 = self.npu_op_exec_attrs(input_x1, nan, posinf, neginf)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_nan_to_num_3_3_3_3_attrs(self):
        input_x1 = self.generate_data(-100, 100, (3, 3, 3, 3), np.float32)
        nan = 10
        posinf = 100
        neginf = -100
        cpu_output1 = self.cpu_op_exec_attrs(input_x1, nan, posinf, neginf)
        npu_output1 = self.npu_op_exec_attrs(input_x1, nan, posinf, neginf)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_nan_to_num_3_3_float16(self):
        input_x1 = self.generate_data(-100, 100, (3, 3), np.float16)
        input_x1_cpu = input_x1.float()
        cpu_output1 = self.cpu_op_exec(input_x1_cpu).astype(np.float16)
        npu_output1 = self.npu_op_exec(input_x1)
        cpu_output = self.min_inf_to_value(self.max_inf_to_value(cpu_output1))
        npu_output = self.min_inf_to_value(self.max_inf_to_value(npu_output1))
        self.assertRtolEqual(cpu_output, npu_output)

    def test_nan_to_num_3_3_3_3_float16(self):
        input_x1 = self.generate_data(-100, 100, (3, 3, 3, 3), np.float16)
        input_x1_cpu = input_x1.float()
        cpu_output1 = self.cpu_op_exec(input_x1_cpu).astype(np.float16)
        npu_output1 = self.npu_op_exec(input_x1)
        cpu_output = self.min_inf_to_value(self.max_inf_to_value(cpu_output1))
        npu_output = self.min_inf_to_value(self.max_inf_to_value(npu_output1))
        self.assertRtolEqual(cpu_output, npu_output)

    def test_nan_to_num_3_3_out(self):
        input_x1 = self.generate_data(-100, 100, (3, 3), np.float32)
        output_y = self.generate_data(-100, 100, (3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1)
        npu_output1 = self.npu_op_exec_out(input_x1, output_y)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_nan_to_num_3_3_3_3_out(self):
        input_x1 = self.generate_data(-100, 100, (3, 3, 3, 3), np.float32)
        output_y = self.generate_data(-100, 100, (3, 3, 3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1)
        npu_output1 = self.npu_op_exec_out(input_x1, output_y)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_nan_to_num_3_3_inplace(self):
        input_x1 = self.generate_data(-100, 100, (3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1)
        npu_output1 = self.npu_op_exec_inplace(input_x1)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_nan_to_num_3_3_3_3_inplace(self):
        input_x1 = self.generate_data(-100, 100, (3, 3, 3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1)
        npu_output1 = self.npu_op_exec_inplace(input_x1)
        self.assertRtolEqual(cpu_output1, npu_output1)


if __name__ == "__main__":
    run_tests()

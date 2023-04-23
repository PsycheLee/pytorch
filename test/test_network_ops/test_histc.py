# Copyright (c) 2023, Huawei Technologies.All rights reserved.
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

class TestHistc(TestCase):
    def generate_data(self, min_d, max_d, shape, dtype):
        input_x = np.random.uniform(min_d, max_d, shape).astype(dtype)
		input_x = input_x.astype(np.float32)
        npu_input = torch.from_numpy(input_x)
        return npu_input

    def cpu_op_exec(self, input_x, bins, min, max):
        output = torch.histc(input_x, bins, min, max)
        output = output.numpy()
        return output.astype(np.float32)

    def npu_op_exec(self, input_x, bins, min, max):
        input1 = input_x.to("npu")
        output = torch.histc(input1, bins, min, max)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_out(self, input_x, bins, min, max, output_y):
        input_x = input_x.to("npu")
        output = output_y.to("npu")
        torch.histc(input_x, bins, min, max, out=output)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_histc_3_3_float32(self):
        input_x1 = self.generate_data(-3, 10, (3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, 0.0, 10.0)
        npu_output1 = self.npu_op_exec(input_x1, 100, 0.0, 10.0)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_100_100_float32(self):
        input_x1 = self.generate_data(-3, 10, (100, 100), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, 0.0, 10.0)
        npu_output1 = self.npu_op_exec(input_x1, 100, 0.0, 10.0)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_10_10_10_10_float32(self):
        input_x1 = self.generate_data(-3, 10, (10, 10, 10, 10), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, -1.0, 10.0)
        npu_output1 = self.npu_op_exec(input_x1, 100, -1.0, 10.0)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_3_3_out_float32(self):
        input_x1 = self.generate_data(-3, 10, (3, 3), np.float32)
        output_y = self.generate_data(-3, 10, (3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, 0.0, 10.0)
        npu_output1 = self.npu_op_exec_out(input_x1, 100, 0.0, 10.0, output_y)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_100_100_out_float32(self):
        input_x1 = self.generate_data(-3, 10, (100, 100), np.float32)
        output_y = self.generate_data(-3, 10, (100, 100), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, 0.0, 10.0)
        npu_output1 = self.npu_op_exec_out(input_x1, 100, 0.0, 10.0, output_y)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_10_10_10_10_out_float32(self):
        input_x1 = self.generate_data(-3, 10, (10, 10, 10, 10), np.float32)
        output_y = self.generate_data(-3, 10, (10, 10, 10, 10), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, -1.0, 10.0)
        npu_output1 = self.npu_op_exec_out(input_x1, 100, -1.0, 10.0, output_y)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_def_attr_3_3_float32(self):
        input_x1 = self.generate_data(-3, 10, (3, 3), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, 0.0, 0.0)
        npu_output1 = self.npu_op_exec(input_x1, 100, 0.0, 0.0)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_def_attr_100_100_float32(self):
        input_x1 = self.generate_data(-3, 10, (100, 100), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, 0.0, 0.0)
        npu_output1 = self.npu_op_exec(input_x1, 100, 0.0, 0.0)
        self.assertRtolEqual(cpu_output1, npu_output1)

    def test_histc_def_attr_10_10_10_10_float32(self):
        input_x1 = self.generate_data(-3, 10, (10, 10, 10, 10), np.float32)
        cpu_output1 = self.cpu_op_exec(input_x1, 100, 0.0, 0.0)
        npu_output1 = self.npu_op_exec(input_x1, 100, 0.0, 0.0)
        self.assertRtolEqual(cpu_output1, npu_output1)


if __name__ == "__main__":
    run_tests()

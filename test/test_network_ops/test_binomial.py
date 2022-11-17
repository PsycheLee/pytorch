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

class TestBinomial(TestCase):

    def generate_data(self, min_d, max_d, shape, dtype):
        rand_data = np.random.uniform(min_d, max_d, size=shape)
        input_x = np.array(rand_data, dtype=dtype)
        npu_input = torch.from_numpy(input_x)
        return npu_input

    def assert_binomial(self, npu_output1, input_x1):
        for i in range(input_x1.flatten().shape[0]):
            self.assertLessEqual(npu_output1.flatten()[i], input_x1.flatten()[i])

    def test_binomial_3_float32(self):
        input_x1 = self.generate_data(0, 100, (3), np.float32)
        input_x2 = self.generate_data(0, 1, (3), np.float32)
        npu_output1 = torch.binomial(input_x1, input_x2)
        self.assert_binomial(npu_output1, input_x1)

    def test_binomial_3x3_float32(self):
        input_x1 = self.generate_data(0, 100, (3, 3), np.float32)
        input_x2 = self.generate_data(0, 1, (3), np.float32)
        npu_output1 = torch.binomial(input_x1, input_x2)
        self.assert_binomial(npu_output1, input_x1)

    def test_binomial_3x3x3_float64(self):
        input_x1 = self.generate_data(0, 100, (3, 3, 3), np.float64)
        input_x2 = self.generate_data(0, 1, (3, 3), np.float64)
        npu_output1 = torch.binomial(input_x1, input_x2)
        self.assert_binomial(npu_output1, input_x1)

    def test_binomial_3x3x3x3_float32(self):
        input_x1 = self.generate_data(0, 100, (3, 3, 3, 3), np.float32)
        input_x2 = self.generate_data(0, 1, (3, 3), np.float32)
        npu_output1 = torch.binomial(input_x1, input_x2)
        self.assert_binomial(npu_output1, input_x1)

    def test_binomial_3x3x3x3x3_float64(self):
        input_x1 = self.generate_data(0, 100, (3, 3, 3, 3, 3), np.float64)
        input_x2 = self.generate_data(0, 1, (3, 3, 3), np.float64)
        npu_output1 = torch.binomial(input_x1, input_x2)
        self.assert_binomial(npu_output1, input_x1)


if __name__ == "__main__":
    run_tests()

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
import torch_npu
import numpy as np

from torch_npu.testing.testcase import TestCase, run_tests


class TestNpuDeformableConv2d(TestCase):
    def create_single_npu_tensor(self, item, minvalue, maxvalue):
        dtype = item[0]
        format1 = item[1]
        shape = item[2]
        input1 = np.random.uniform(minvalue, maxvalue, shape).astype(dtype)
        npu_input = torch.from_numpy(input1).to("npu")
        if format1 != -1:
            npu_input = npu_input.npu_format_cast(format1)
        return npu_input

    def npu_to_exec(self, input, weight, offset, bias, kernel_size, stride, padding,
                    dilation=[1, 1, 1, 1], groups=1, deformable_groups=1, modulated=True):
        output, offset_out = torch_npu.npu_deformable_conv2d(input, weight, offset, bias, kernel_size=kernel_size,
                                                             stride=stride, padding=padding)
        return output, offset_out

    def test_npu_deformable_conv2d(self):
        torch.random.manual_seed(1234)
        kernel_size = (5, 5)
        np.random.seed(1234)
        input_data = self.create_single_npu_tensor([np.float32, 0, (16, 32, 32, 32)], 0, 10)
        weight = self.create_single_npu_tensor([np.float32, 0, (32, 32, 5, 5)], 0, 10)
        offset = self.create_single_npu_tensor([np.float32, 0, (16, 75, 32, 32)], 0, 10)
        stride = [1, 1, 1, 1]
        padding = [2, 2, 2, 2]
        output_shape = [16, 32, 32, 32]

        npu_output, npu_offset = self.npu_to_exec(input_data, weight, offset, None, kernel_size, stride, padding)
        npu_output_shape = npu_output.shape
        self.assertEqual(npu_output_shape, output_shape)

        output_select = npu_output.select(1, 2).select(1, 2).select(1, 2)
        expect_output = torch.tensor([65504., 65504., 65504., 65504., 65504., 65504., 65504., 65504., 65504.,
                                      65504., 65504., 65504., 65504., 65504., 65504., 65504.])
        self.assertRtolEqual(expect_output, output_select)

        offset_out_select = npu_offset.select(1, 2).select(1, 2).select(1, 2)
        expect_offset_out = torch.tensor([13.6374, 6.0295, 79.6111, 33.5996, 53.6248, 62.2289, 14.3497, 47.6463,
                                          52.3312, 34.1246, 8.6705, 3.3515, 9.9513, 15.3604, 38.9772, 57.1306])
        self.assertRtolEqual(expect_offset_out, offset_out_select.cpu.detach())


if __name__ == "__main__":
    run_tests()
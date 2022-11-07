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

import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


channel_shuffle = torch.nn.ChannelShuffle(2)

shape_format_dic = {"int8":[[np.int8, -1, (4, 6, 2, 3)]],
                    "uint8":[[np.uint8, -1, (4, 6, 2, 3)]],
                    "int16":[[np.int16, -1, (4, 6, 2, 3)]],
                    "int32":[[np.int32, -1, (4, 6, 2, 3)]],
                    "int64":[[np.int64, -1, (4, 6, 2, 3)]],
                    "float16":[[np.float16, -1, (4, 6, 2, 3)]]
                    }

class TestLe(TestCase):
    def cpu_op_exec(self, cpu_input): 
        output = channel_shuffle(cpu_input) 
        output = output.numpy()
        return output

    def npu_op_exec(self, npu_input): 
        output = channel_shuffle(npu_input)
        output = output.to("cpu") 
        output = output.numpy() 
        return output

    def test_shuffle_channel_int8(self, device="npu"):
        shape_format = shape_format_dic["int8"]
        cpu_input, npu_input = create_common_tensor(shape_format[0], 1, 100)
        cpu_output = self.cpu_op_exec(cpu_input)
        npu_output = self.npu_op_exec(npu_input)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_shuffle_channel_uint8(self, device="npu"):
        shape_format = shape_format_dic["uint8"]
        cpu_input, npu_input = create_common_tensor(shape_format[0], 1, 100)
        cpu_output = self.cpu_op_exec(cpu_input)
        npu_output = self.npu_op_exec(npu_input)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_shuffle_channel_int16(self, device="npu"):
        shape_format = shape_format_dic["int16"]
        cpu_input, npu_input = create_common_tensor(shape_format[0], 1, 100)
        cpu_output = self.cpu_op_exec(cpu_input)
        npu_output = self.npu_op_exec(npu_input)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_shuffle_channel_int32(self, device="npu"):
        shape_format = shape_format_dic["int32"]
        cpu_input, npu_input = create_common_tensor(shape_format[0], 1, 100)
        cpu_output = self.cpu_op_exec(cpu_input)
        npu_output = self.npu_op_exec(npu_input)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_shuffle_channel_int64(self, device="npu"):
        shape_format = shape_format_dic["int64"]
        cpu_input, npu_input = create_common_tensor(shape_format[0], 1, 100)
        cpu_output = self.cpu_op_exec(cpu_input)
        npu_output = self.npu_op_exec(npu_input)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_shuffle_channel_float16(self, device="npu"):
        shape_format = shape_format_dic["float16"]
        cpu_input, npu_input = create_common_tensor(shape_format[0], 1, 100)
        cpu_output = self.cpu_op_exec(cpu_input)
        npu_output = self.npu_op_exec(npu_input)
        self.assertRtolEqual(cpu_output, npu_output)

if __name__ == '__main__':
    run_tests()
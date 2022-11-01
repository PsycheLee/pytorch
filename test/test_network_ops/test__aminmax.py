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


class Test__Aminmax(TestCase):
    def cpu_op_exec(self, input0):
        output = torch._aminmax(input0)
        return output.numpy()

    def npu_op_exec(self, input0):
        output = torch._aminmax(input0)
        output = output.cpu()
        return output.numpy()

    def test__aminmax_shape_format(self, device="npu"):
        shape_format = [
                [[np.int32, 0, [256, 1000]],
                 [np.float, 0, [1000]],
                 [np.int8, 0, [2, 256, 1000]],
                 [np.bool, 0, [256, 1000, 4, 4]],
                 [np.int64, 0, [256, 1000, 5]],
                ],
        ]

        for item in shape_format:
            cpu_input = create_common_tensor(item[0], 0, 100)
            npu_input = cpu_input.npu()
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)
            self.assertRtolEqual(cpu_output, npu_output)

    def test__aminmax_dim_shape_format(self, device="npu"):
        shape_format = [
                [[np.int32, 0, [256, 1000], 0, True],
                [np.int32, 0, [256, 1000], 0, False],
                [np.float, 0, [1000], 0, True],
                [np.int8, 0, [2, 256, 1000], 1, False],
                [np.bool, 0, [256, 1000, 4, 4], 3, True],
                [np.int64, 0, [256, 1000, 5], 0, False],
                ],
        ]

        for item in shape_format:
            cpu_input = create_common_tensor(item[0], 0, 100)
            npu_input = cpu_input.npu()
            cpu_output = self.cpu_op_exec(cpu_input, item[1], item[2])
            npu_output = self.npu_op_exec(npu_input, item[1], item[2])
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()
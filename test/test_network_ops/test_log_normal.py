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


class TestLogNormalReverse(TestCase):

    def test_log_normal_reverse(self, device="npu"):
        shape_format = [
            [(2,), 1.0, 2.0, np.float16],
            [(6, 8), 5.0, 6.0, np.float32],
            [(3, 6, 34), 4.0, 10.0, np.float16],
            [(5, 6, 7, 8), 7.0, 8.0, np.float32]
        ]

        for item in shape_format:
            input1 = np.random.uniform(-100, 100, item[0]).astype(item[3])
            input1 = torch.from_numpy(input1).npu()
            input1.log_normal_(item[1], item[2])

    def test_log_normal_reverse_trans(self, device="npu"):
        shape_format = [
            [(2,), 1.0, 2.0, np.float16],
            [(6, 8), 5.0, 6.0, np.float32],
            [(3, 6, 34), 4.0, 10.0, np.float16],
            [(5, 6, 7, 8), 7.0, 8.0, np.float32]
        ]

        for item in shape_format:
            input1 = np.random.uniform(-100, 100, item[0]).astype(item[3])
            input1 = torch.from_numpy(input1).npu()
            input1 = torch_npu.npu_format_cast(input1, 3)
            input1.log_normal_(item[1], item[2])


if __name__ == "__main__":
    run_tests()

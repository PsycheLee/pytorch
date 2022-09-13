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

class TestUniqueDim(TestCase):
    def test_unique_dim(self, device="npu"):
        shape_format = [
                        [[torch.int32, (2, 3)], 0],
                        [[torch.long, (2, 3)], 1],
                        [[torch.float32, (2, 3)], 0],
                        [[torch.int32, (2, 3)], 0],
                        [[torch.long, (2, 3)], 0],
                        [[torch.float32, (2, 3)], 0]
        ]
        for item in shape_format:
            cpu_input = torch.rand(item[0][1]).random_(0, 3).to(item[0][0])
            npu_input = cpu_input.npu()
            if item[0][0] == torch.float16:
                cpu_input = cpu_input.float()
            cpu_output, cpu_residx, cpu_counts = torch.unique(cpu_input, sorted=True,
                                                       return_inverse=True,return_counts=True,dim=item[1])
            npu_output, npu_residx, npu_counts = torch.unique(npu_input, sorted=True,
                                                       return_inverse=True,return_counts=True,dim=item[1])
            if item[0][0] == torch.float16:
                cpu_output = cpu_output.half()
            self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())
            self.assertRtolEqual(cpu_residx.numpy(), npu_residx.cpu().numpy())
            self.assertRtolEqual(cpu_counts.numpy(), npu_counts.cpu().numpy())

if __name__ == "__main__":
    run_tests() 
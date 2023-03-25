# Copyright (c) 2023 Huawei Technologies Co., Ltd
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
import copy
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.decorator import graph_mode
from torch_npu.testing.common_utils import create_common_tensor

class TestGroupNormBackward(TestCase):
    def cpu_op_exec(self, input1, num_groups):
        input1.requires_grad_(True)
        output = torch.nn.functional.group_norm(input1, num_groups)
        output.backward(torch.ones_like(output))
        input_grad = input1.grad

        output = output.detach().numpy()
        input_grad = input_grad.detach().numpy()

        return output, input_grad

    def npu_op_exec(self, input1, num_groups):
        input1.requires_grad_(True)
        output = torch.nn.functional.group_norm(input1, num_groups).to("npu")
        output.backward(torch.ones_like(output))
        input_grad = input1.grad

        output = output.detach().cpu().float().numpy()
        input_grad = input_grad.detach().cpu().float().numpy()

        return output, input_grad

    @graph_mode
    def test_GroupNorm_Backward_default(self):
        # create inputs and params
        format_list = [0, 3]
        shape_list = [[20, 6, 10, 10], [20, 2, 10, 10]]
        dtype_list = [np.float32]
        num_groups = [2]
        shape_format = [
            [[i, j, k], m] for i in dtype_list for j in format_list for k in shape_list for m in num_groups
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -100, 100)
        
        # run exec
        cpu_output, cpu_input_grad = self.cpu_op_exec(cpu_input1, item[1])
        npu_output, npu_input_grad = self.npu_op_exec(npu_input1, item[1])

        # comparison results
        self.assertRtolEqual(cpu_output, npu_output)
        self.assertRtolEqual(cpu_input_grad, npu_input_grad)

if __name__ == "__main__":
    run_tests()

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
from torch_npu.testing.decorator import graph_mode
from torch_npu.testing.common_utils import create_common_tensor


class TestGroupNorm(TestCase):
    def cpu_op_exec(self, input1, num_groups, num_channels, eps, affine):
        flag = False
        if input1.dtype == torch.float16:
            input1 = input1.to(torch.float32)
            flag = True
        m = torch.nn.GroupNorm(num_groups, num_channels, eps, affine=affine)
        output = m(input1)
        if flag:
            output = output.to(torch.float16)
        output_cpu = output.detach().numpy()
        return output_cpu

    def npu_op_exec_new(self, input1, num_groups, num_channels, eps, affine):
        flag = False
        if input1.dtype == torch.float16:
            input1 = input1.to(torch.float32)
            flag = True
        m = torch.nn.GroupNorm(num_groups, num_channels, eps, affine=affine)
        m = m.to("npu")
        output = m(input1)
        if flag:
            output = output.to(torch.float16)
        output = output.to("cpu").detach().numpy()
        return output

    @graph_mode
    def test_groupnorm_shape_format(self):
        format_list = [-1, 3, 0]
        shape_list = [(10, 32, 35, 45), (256, 112, 7, 7), (256, 112, 14, 14), (10, 56, 28, 28), (10, 56, 56, 56)]
        group_list = [1, 2, 4, 8]
        affine_list = [True]
        eps_list = [1e-5]
        dtype_list = [np.float16, np.float32]
        shape_format = [
            [[z, i, j], g, e, h] for z in dtype_list for i in format_list
            for j in shape_list for g in group_list for e in eps_list for h in affine_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 0, 10)
            cpu_output = self.cpu_op_exec(cpu_input1, item[1], item[0][2][1], item[2], item[3])
            npu_output = self.npu_op_exec_new(npu_input1, item[1], item[0][2][1], item[2], item[3])
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()

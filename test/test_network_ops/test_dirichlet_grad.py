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

import copy
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestDirichletGrad(TestCase):
    def cpu_op_exec(self, x, alpha, total):
        output = torch._dirichlet_grad(x, alpha, total)
        output = output.numpy()
        return output


    def npu_op_exec(self, x, alpha, total):
        x = x.to("npu")
        alpha = alpha.to("npu")
        total = total.to("npu")
        output = torch._dirichlet_grad(x, alpha, total)
        output = output.to("cpu")
        output = output.numpy()
        return output


    def test_dirichlet_grad_float32(self):
        shape_format = [
            [[np.float32, -1, [16]], [np.float32, -1, [16]], [np.float32, -1, [16]]],
            [[np.float32, -1, [4, 4]], [np.float32, -1, [4, 4]], [np.float32, -1, [4, 4]]],
            [[np.float32, -1, [2, 2, 4]], [np.float32, -1, [2, 2, 4]], [np.float32, -1, [2, 2, 4]]],
            [[np.float32, -1, [2, 2, 2, 2]],[np.float32, -1, [2, 2, 2, 2]],[np.float32, -1, [2, 2, 2, 2]]],
            [[np.float32, -1, [2, 2, 2, 2, 2]],[np.float32, -1, [2, 2, 2, 2, 2]],[np.float32, -1, [2, 2, 2, 2, 2]]],
        ]
        for item in shape_format:
            cpu_x, npu_x = create_common_tensor(item[0], 0, 10)
            cpu_alpha, npu_alpha = create_common_tensor(item[1], 0, 10)
            cpu_total, npu_total = create_common_tensor(item[2], 0, 10)
            cpu_output = self.cpu_op_exec(cpu_x,cpu_alpha,cpu_total)
            npu_output = self.npu_op_exec(cpu_x,cpu_alpha,cpu_total)
            self.assertRtolEqual(cpu_output, npu_output)


    def test_dirichlet_grad_double(self):
        shape_format = [
            [[np.double, -1, [16]], [np.double, -1, [16]], [np.double, -1, [16]]],
            [[np.double, -1, [4, 4]], [np.double, -1, [4, 4]], [np.double, -1, [4, 4]]],
            [[np.double, -1, [2, 2, 4]], [np.double, -1, [2, 2, 4]], [np.double, -1, [2, 2, 4]]],
            [[np.double, -1, [2, 2, 2, 2]],[np.double, -1, [2, 2, 2, 2]],[np.double, -1, [2, 2, 2, 2]]],
            [[np.double, -1, [2, 2, 2, 2, 2]],[np.double, -1, [2, 2, 2, 2, 2]],[np.double, -1, [2, 2, 2, 2, 2]]],
        ]
        for item in shape_format:
            cpu_x, npu_x = create_common_tensor(item[0], 0, 10)
            cpu_alpha, npu_alpha = create_common_tensor(item[1], 0, 10)
            cpu_total, npu_total = create_common_tensor(item[2], 0, 10)
            cpu_output = self.cpu_op_exec(cpu_x,cpu_alpha,cpu_total)
            npu_output = self.npu_op_exec(cpu_x,cpu_alpha,cpu_total)
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()


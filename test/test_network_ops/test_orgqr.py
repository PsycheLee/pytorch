# Copyright (c) 2022, Huawei Technologies. All rights reserved.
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


class Testorgqr(TestCase):

    def cpu_op_exec(self, input1, tau):
        output = torch.orgqr(input1, tau)
        return output.numpy()

    def npu_op_exec(self, input1, tau):
        y = torch.orgqr(input1, tau)
        y = y.to("cpu").numpy()
        return y

    def npu_op_exec_tuple(self, input1, tau):
        y = torch.orgqr(input1.to("npu"), tau)
        y = y.to("cpu").numpy()
        return y

    def npu_op_exec_out(self, input1, tau, input2):
        torch.orgqr(input1, tau, out = input2)
        out = input2.to("cpu").numpy()
        return out

    def test_orgqr_shape_format(self, device="npu"):
        dtype_list = [np.float32, np.double]
        format_list = [-1]
        # Note:
        # precision may be lost if the magnitudes of the elements of input are large
        shape_list = [
            [5, 4],
            [5, 10 ,5]
        ]
        tau_shape_list = [
            [4],
            [5, 4]
        ]
        shape_format = [
            [[d, i, j]] for d in dtype_list for i in format_list
                    for j in shape_list
        ]
        tau_shape_format = [
            [[d, i, j]] for d in dtype_list for i in format_list
                        for j in tau_shape_list
        ]
        for i in range(4):
            cpu_input1, npu_input1 = create_common_tensor(shape_format[i][0], -10.0, 10.0)
            cpu_tau, npu_tau = create_common_tensor(tau_shape_format[i][0], 1.01, 1.2)
            npu_input2 = torch.empty(0).to(npu_input1.dtype).npu()
            cpu_output1 = self.cpu_op_exec(cpu_input1, cpu_tau)
            npu_output1 = self.npu_op_exec(npu_input1, npu_tau)
            npu_output1_out = self.npu_op_exec_out(npu_input1, npu_tau, npu_input2)

            self.assertRtolEqual(cpu_output1, npu_output1)
            self.assertRtolEqual(npu_output1_out, npu_output1)


if __name__ == "__main__":
    run_tests()

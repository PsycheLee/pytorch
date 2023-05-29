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


import copy
import torch
import numpy as np

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestGruCellBackward(TestCase):

    def test_gru_cell_backward(self):
        shape_format = [
            [[np.float16, (32, 64), (32, 32)], 64, 32],
            [[np.float16, (32, 64), (32, 32)], 64, 32],
            [[np.float32, (32, 64), (32, 32)], 64, 32],
            [[np.float32, (32, 64), (32, 64)], 64, 64],
            [[np.float32, (1, 64), (1, 64)], 64, 64],
        ]

        for item in shape_format:
            cpu_gru_cell = torch.nn.GRUCell(input_size=item[1], hidden_size=item[2])
            npu_gru_cell = copy.deepcopy(cpu_gru_cell).npu()

            input1 = np.random.uniform(0, 1, item[0][1]).astype(item[0][0])
            hidden = np.random.uniform(0, 1, item[0][2]).astype(item[0][0])
            cpu_input = torch.from_numpy(input1.astype(np.float32))
            cpu_hidden = torch.from_numpy(hidden.astype(np.float32))
            cpu_input.requires_grad_(True)
            cpu_hidden.requires_grad_(True)
            npu_input = torch.from_numpy(input1).npu()
            npu_hidden = torch.from_numpy(hidden).npu()
            npu_input.requires_grad_(True)
            npu_hidden.requires_grad_(True)

            cpu_output_h = cpu_gru_cell(cpu_input, cpu_hidden)
            npu_output_h = npu_gru_cell(npu_input, npu_hidden)

            self.assertRtolEqual(cpu_output_h.detach().numpy(), npu_output_h.cpu().detach().numpy().astype(np.float32),
                                 prec=1.e-1)

            cpu_input.retain_grad()
            cpu_output_h.backward(torch.ones(cpu_output_h.size(), dtype=torch.float))
            cpu_dx = cpu_input.grad
            cpu_dh = cpu_hidden.grad

            npu_input.retain_grad()
            npu_output_h.backward(torch.ones(npu_output_h.size(), dtype=torch.float).npu())
            npu_dx = npu_input.grad
            npu_dh = npu_hidden.grad

            self.assertRtolEqual(cpu_dx.numpy(), npu_dx.cpu().numpy().astype(np.float32), prec=1.e-1)
            self.assertRtolEqual(cpu_dh.numpy(), npu_dh.cpu().numpy().astype(np.float32), prec=1.e-1)


if __name__ == "__main__":
    run_tests()

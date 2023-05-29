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


class TestGruCell(TestCase):
    def test_gru_cell(self, device="npu"):
        shape_format = [
                        [[np.float16, (3, 2)], [np.float16, (3, 2)], 2, 2, True],
                        [[np.float32, (1, 1)], [np.float32, (1, 2)], 1, 2, False],
                        [[np.float16, (3, 1)], [np.float16, (3, 2)], 1, 2, True],
                        [[np.float32, (1, 2)], [np.float32, (1, 3)], 2, 3, False],
                        [[np.float16, (1, 1)], [np.float16, (1, 1)], 1, 1, True],
        ]

        for item in shape_format:
            cpu_gru_cell = torch.nn.GRUCell(input_size=item[2], hidden_size=item[3], bias=item[-1])
            npu_gru_cell = copy.deepcopy(cpu_gru_cell).npu()

            input1 = np.random.uniform(0, 1, item[0][1]).astype(item[0][0])
            if item[0][0] == np.float16:
                cpu_input1 = torch.from_numpy(input1.astype(np.float32))
            else:
                cpu_input1 = torch.from_numpy(input1)
            npu_input1 = torch.from_numpy(input1).npu()

            h0 = np.random.uniform(0, 1, item[1][1]).astype(item[1][0])
            if item[1][0] == np.float16:
                cpu_h0 = torch.from_numpy(h0.astype(np.float32))
            else:
                cpu_h0 = torch.from_numpy(h0)
            npu_h0 = torch.from_numpy(h0).npu()

            cpu_output_h = cpu_gru_cell(cpu_input1, cpu_h0)
            npu_output_h = npu_gru_cell(npu_input1, npu_h0)

            if item[0][0] == np.float16:
                self.assertRtolEqual(cpu_output_h.detach().numpy().astype(np.float16),
                    npu_output_h.cpu().detach().numpy())
            else:
                # Ascend: fp33 isn't enough precision, relaxation of precision requirement temporary
                self.assertRtolEqual(cpu_output_h.detach().numpy(), npu_output_h.cpu().detach().numpy(), prec=1.e-1)


if __name__ == "__main__":
    run_tests()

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

import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


class TestMoeTutel(TestCase):
    def cpu_op_exec(self, x, gates, indices, locations, capacity, batch_size, sample_size, hidden):
        x.requires_grad = True
        gates.requires_grad = True
        out = torch.zeros([batch_size, capacity, hidden]).float()
        for tensor_idx in range(batch_size):
            for i in range(sample_size):
                if locations[tensor_idx, i] < capacity and indices[tensor_idx, i] >= 0:
                    out[indices[tensor_idx, i], locations[tensor_idx, i], :] = gates[tensor_idx, i] * x[i, :]
        out.backward(torch.ones_like(out))
        x_grad = x.grad.numpy()
        gates_grad = gates.grad.numpy()
        return x_grad, gates_grad

    def npu_op_exec(self, x, gates, indices, locations, capacity):
        x.requires_grad = True
        gates.requires_grad = True
        out = torch_npu.npu_moe_tutel(x, gates, indices, locations, capacity)
        out.backward(torch.ones_like(out))
        x_grad = x.grad.detach().cpu().numpy()
        gates_grad = gates.grad.detach().cpu().numpy()
        return x_grad, gates_grad

    def gen_data_gates(self, shape, dtype):
        cpu_input = torch.rand(shape).bool().float()
        npu_input = cpu_input.npu()
        return cpu_input, npu_input

    def gen_data_indices(self, shape):
        batch_size = shape[0]
        sample_size = shape[1]
        cpu_input = torch.zeros((1, sample_size)).int()
        indices = torch.ones((1, sample_size)).int()
        for i in range(batch_size - 1):
            cpu_input = torch.cat((cpu_input, torch.mul(indices, torch.tensor(i + 1, dtype=torch.int32))), 0)
        npu_input = cpu_input.npu()
        return cpu_input, npu_input

    def gen_data_locations(self, shape):
        batch_size = shape[0]
        sample_size = shape[1]
        cpu_input = torch.arange(0, sample_size).reshape(1, sample_size).int()
        cpu_input = cpu_input.repeat(batch_size, 1)
        npu_input = cpu_input.npu()
        return cpu_input, npu_input

    def test_moe_tutel(self):
        dtype_list = [torch.float32]
        shape_list = [
            [[2, 5], [5, 16], 6],
            [[3, 6], [6, 16], 6],
            [[4, 7], [7, 32], 12],
            [[5, 8], [8, 32], 12],
        ]
        items = [
            [shape, dtype]
            for shape in shape_list
            for dtype in dtype_list
        ]
        for shape, dtype in items:
            capacity = shape[2]
            batch_size = shape[0][0]
            sample_size = shape[0][1]
            hidden = shape[1][1]
            cpu_x, npu_x = self.gen_data(shape[1], dtype)
            cpu_gates, npu_gates = self.gen_data_gates(shape[0], dtype)
            cpu_indices, npu_indices = self.gen_data_indices(shape[0])
            cpu_locations, npu_locations = self.gen_data_locations(shape[0])
            cpu_grad1, cpu_grad2 = self.cpu_op_exec(cpu_x, cpu_gates, cpu_indices, cpu_locations, capacity, batch_size,
                                                    sample_size, hidden)
            npu_grad1, npu_grad2 = self.npu_op_exec(npu_x, npu_gates, npu_indices, npu_locations, capacity)
            self.assertRtolEqual(cpu_grad1, npu_grad1)
            self.assertRtolEqual(cpu_grad2, npu_grad2)


if __name__ == '__main__':
    run_tests()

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
from torch_npu.testing.common_utils import create_common_tensor


class TestNuclearNorm(TestCase):

    def nuclear_norm_output_size(self, data, dimVal, keepdimVal):
        output_size = list(data.size())
        for i, _ in enumerate(dimVal):
            if dimVal[i] < 0:
                dimVal[i] = dimVal[i] + data.dim()
        sorted_dimval = sorted(dimVal, reverse = True)
        for i in sorted_dimval:
            if i < data.dim() and keepdimVal:
                output_size[i] = 1
            if i < data.dim() and not keepdimVal:
                output_size.pop(i)
        return output_size

    def nuclear_norm_output_size_without_dim(self, data, keepdimVal):
        output_size = list(data.size())
        if keepdimVal:
            output_size = [1, 1]
        if not keepdimVal:
            output_size = []
        return output_size

    def generate_random_attr_dim(self, input_rank):
        dim_range = list(range(-input_rank, input_rank))
        while True:
            dim = np.random.choice(dim_range, 2, replace = False).tolist()
            if abs(dim[0] - dim[1]) == input_rank:
                continue
            else:
                break
        return dim

    def cpu_dim_out_exec(self, data, dimVal, keepdimVal):
        output_size = self.nuclear_norm_output_size(data, dimVal, keepdimVal)
        cpu_output = torch.randn(output_size)
        torch.norm(data, p = 'nuc', dim = dimVal, keepdim = keepdimVal, out = cpu_output)
        return cpu_output.numpy()

    def npu_dim_out_exec(self, data, dimVal, keepdimVal):
        npu_output = torch.tensor([]).npu()
        torch.norm(data, p = 'nuc', dim = dimVal, keepdim = keepdimVal, out = npu_output)
        return npu_output.cpu().numpy()

    def cpu_dim_exec(self, data, dimVal, keepdimVal):
        cpu_output = torch.norm(data, p = 'nuc', dim = dimVal, keepdim = keepdimVal)
        return cpu_output.numpy()

    def npu_dim_exec(self, data, dimVal, keepdimVal):
        npu_output = torch.norm(data, p = 'nuc', dim = dimVal, keepdim = keepdimVal)
        return npu_output.cpu().numpy()

    def cpu_out_exec(self, data, keepdimVal):
        output_size = self.nuclear_norm_output_size_without_dim(data, keepdimVal)
        cpu_output = torch.randn(output_size)
        torch.norm(data, p = 'nuc', keepdim = keepdimVal, out = cpu_output)
        return cpu_output.numpy()

    def npu_out_exec(self, data, keepdimVal):
        npu_output = torch.tensor([]).npu()
        torch.norm(data, p = 'nuc', keepdim = keepdimVal, out = npu_output)
        return npu_output.cpu().numpy()

    def cpu_exec(self, data, keepdimVal):
        cpu_output = torch.norm(data, p = 'nuc', keepdim = keepdimVal)
        return cpu_output.numpy()

    def npu_exec(self, data, keepdimVal):
        npu_output = torch.norm(data, p = 'nuc', keepdim = keepdimVal)
        return npu_output.cpu().numpy()

    def test_nuclear_norm_dim_out(self):
        shape_format = [
            [[np.float32, 0, (26, 42)]],
            [[np.float32, 0, (32, 15, 10)]],
            [[np.float32, 0, (21, 12, 54, 55)]],
            [[np.float32, 0, (33, 14, 32, 24, 12)]],
        ]

        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            dim = self.generate_random_attr_dim(cpu_input.dim())
            cpu_out = self.cpu_dim_out_exec(cpu_input, dim, True)
            npu_out = self.npu_dim_out_exec(npu_input, dim, True)
            self.assertRtolEqual(cpu_out, npu_out)

            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            dim = self.generate_random_attr_dim(cpu_input.dim())
            cpu_out = self.cpu_dim_out_exec(cpu_input, dim, False)
            npu_out = self.npu_dim_out_exec(npu_input, dim, False)
            self.assertRtolEqual(cpu_out, npu_out)

    def test_nuclear_norm_dim(self):
        shape_format = [
            [[np.float64, 0, (26, 42)]],
            [[np.float64, 0, (32, 15, 10)]],
            [[np.float64, 0, (21, 12, 54, 55)]],
            [[np.float64, 0, (33, 14, 32, 24, 12)]],
        ]

        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            dim = self.generate_random_attr_dim(cpu_input.dim())
            cpu_out = self.cpu_dim_exec(cpu_input, dim, True)
            npu_out = self.npu_dim_exec(npu_input, dim, True)
            self.assertRtolEqual(cpu_out, npu_out)

            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            dim = self.generate_random_attr_dim(cpu_input.dim())
            cpu_out = self.cpu_dim_exec(cpu_input, dim, False)
            npu_out = self.npu_dim_exec(npu_input, dim, False)
            self.assertRtolEqual(cpu_out, npu_out)

    def test_nuclear_norm_out(self):
        shape_format = [
            [[np.float32, 0, (28, 51)]], [[np.float32, 0, (10, 39)]],
        ]

        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            cpu_out = self.cpu_out_exec(cpu_input, True)
            npu_out = self.npu_out_exec(npu_input, True)
            self.assertRtolEqual(cpu_out, npu_out)

            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            cpu_out = self.cpu_out_exec(cpu_input, False)
            npu_out = self.npu_out_exec(npu_input, False)
            self.assertRtolEqual(cpu_out, npu_out)

    def test_nuclear_norm(self):
        shape_format = [
            [[np.float64, 0, (28, 51)]], [[np.float64, 0, (10, 39)]],
        ]

        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            cpu_out = self.cpu_exec(cpu_input, True)
            npu_out = self.npu_exec(npu_input, True)
            self.assertRtolEqual(cpu_out, npu_out)

            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            cpu_out = self.cpu_exec(cpu_input, False)
            npu_out = self.npu_exec(npu_input, False)
            self.assertRtolEqual(cpu_out, npu_out)


if __name__ == "__main__":
    run_tests()

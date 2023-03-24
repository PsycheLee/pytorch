# Copyright (c) 2020 Huawei Technologies Co., Ltd
# Copyright (c) 2019, Facebook CORPORATION.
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
import numpy as np

import torch
from torch.testing._internal.common_utils import random_lowrank_matrix

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestSvdlowrank(TestCase):
    def cpu_op_exec(self, input1, q):
        output_u, output_s, output_v = torch.svd_lowrank(input1, q=q)
        return output_u, output_s, output_v

    def npu_op_exec(self, input1, q):
        output_u, output_s, output_v = torch.svd_lowrank(input1, q=q)
        output_u = output_u.cpu()
        output_s = output_s.cpu()
        output_v = output_v.cpu()
        return output_u, output_s, output_v

    def test_svdlowrank_fp32(self):
        all_batches = [()]
        for actual_rank, size, all_batches in [
            (2, (17, 4), all_batches),
            (4, (17, 4), all_batches),
            (4, (17, 17), all_batches),
            (10, (100, 40), all_batches),
            (7, (1000, 1000), [()]),
        ]:
            for batches in all_batches:
                rows, columns = size
                cpu_input = random_lowrank_matrix(actual_rank, rows, columns, *batches, device="cpu",
                                                  dtype=torch.float32)
                npu_input = copy.deepcopy(cpu_input).npu()
                q = min(*size)

                cpu_u, cpu_s, cpu_v = self.cpu_op_exec(cpu_input, q)
                npu_u, npu_s, npu_v = self.npu_op_exec(npu_input, q)
                cpu_u, cpu_s, cpu_v = cpu_u[..., :q], cpu_s[..., :q], cpu_v[..., :q]
                npu_u, npu_s, npu_v = npu_u[..., :q], npu_s[..., :q], npu_v[..., :q]

                U, S, V = torch.svd(cpu_input)
                self.assertEqual(cpu_s.shape, npu_s.shape)
                self.assertEqual(cpu_s.shape, npu_s.shape)
                self.assertEqual(cpu_s.shape, npu_s.shape)
                self.assertRtolEqual(S, npu_s)
                self.assertRtolEqual(S, cpu_s)


if __name__ == "__main__":
    run_tests()

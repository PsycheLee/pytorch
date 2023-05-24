# Copyright (c) 2020, Huawei Technologies.All rights reserved.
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
import torch.nn.functional as F

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestEmbeddingBag(TestCase):

    def test_embedding_bag_1d(self):
        cpu_weight = torch.rand(10, 3)
        cpu_weight.to(torch.float)
        cpu_indices = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9])
        cpu_indices.to(torch.int32)
        cpu_offsets = torch.tensor([0, 4])
        cpu_offsets.to(torch.int32)
        npu_weight = cpu_weight.npu().to(torch.float)
        npu_indices = cpu_indices.npu().to(torch.int32)
        npu_offsets = cpu_offsets.npu().to(torch.int32)
        cpu_output1,cpu_output2,cpu_output3,cpu_output4 = torch.embedding_bag(indices=cpu_indices, weight=cpu_weight, offsets=cpu_offsets)
        npu_output1,npu_output2,npu_output3,npu_output4 = torch.embedding_bag(indices=npu_indices, weight=npu_weight, offsets=npu_offsets)
        self.assertRtolEqual(cpu_output1.numpy(), npu_output1.cpu().numpy())
        self.assertRtolEqual(cpu_output2.numpy(), npu_output2.cpu().numpy())
        self.assertRtolEqual(cpu_output3.numpy(), npu_output3.cpu().numpy())
        self.assertRtolEqual(cpu_output4.numpy(), npu_output4.cpu().numpy())


if __name__ == "__main__":
    run_tests()

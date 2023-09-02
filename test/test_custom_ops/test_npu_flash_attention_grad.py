# Copyright (c) 2023 Huawei Technologies Co., Ltd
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

import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


class TestNpuFlashAttentionGrad(TestCase):

    def test_npu_flash_attention_grad(self):
        query = torch.randint(1, 3, (1, 5, 10), dtype=float).npu()
        key = torch.randint(1, 3, (1, 5, 10), dtype=float)
        value = torch.randint(1, 3, (1, 5, 10), dtype=float).npu()
        dx = torch.randint(1, 3, (1, 5, 10), dtype=float).npu()
        pse = torch.randint(1, 3, (1, 5, 10, 5), dtype=float).npu()
        atten_mask = torch.randint(1, 3, (1, 5, 10), dtype=float).npu()
        scalar = 1
        N = 5

        with self.assertRaisesRegex(RuntimeError, "only npu tensor is supported"):
          torch_npu.npu_flash_attention_grad(query, key, value, dx, N, \
              pse=None, \
              padding_mask=None, \
              atten_mask=atten_mask, \
              softmax_max=None, \
              softmax_sum=None, \
              softmax_in=None, \
              attention_in=None, \
              scale_value=0.08838, \
              keep_prob=1., \
              input_layout="BSH", \
              pre_tockens=65536, \
              next_tockens=65536)


if __name__ == "__main__":
    run_tests()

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

import numpy as np
import torch
import torch.nn.functional as F

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestHistc(TestCase):

    def supported_op_exec(self, x, bins, fmin, fmax):
        y = torch.histc(x, bins, fmin, fmax)
        return y.detach()

    def custom_op_exec(self, x, bins, fmin, fmax):
        y = torch_npu.histc(x, bins, fmin, fmax)
        return y.cpu().detach()
    
    def test_npu_rnnt_loss_float32(self):
        x = np.random.uniform(0, 100, (100)).astype(np.float32)
        bins = np.random.randint(low = 1, high = 100)
        fmin = np.random.random_sample() * 100
        fmax = fmin + np.random.random_sample() * 100

        x = torch.from_numpy(x)

        npu_output = self.custom_op_exec(x.npu(), bins.npu(), fmin.npu(), fmax.npu())
        custom_output = self.supported_op_exec(x, bins, fmin, fmax)
        self.assertRtolEqual(custom_output.numpy(), npu_output.numpy())

if __name__ == "__main__":
    run_tests()

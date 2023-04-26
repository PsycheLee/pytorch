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

import torch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.decorator import graph_mode

class TorchDeterministicApiTestCase(TestCase):

    def npu_op_exec(self, data, target, reduction):
        loss = torch.nn.NLLLoss2d(reduction=reduction)
        output = loss(data, target)
        output = output.to("cpu")
        output = output.detach().numpy()
        return output

    def test_npu_setDeterministic(self):
        torch.use_deterministic_algorithms(True)
        res = torch.are_deterministic_algorithms_enabled()
        self.assertEqual(res, True)

        torch.use_deterministic_algorithms(False)
        res = torch.are_deterministic_algorithms_enabled()
        self.assertEqual(res, False)
    
    def test_npu_setDeterministicInTrue(self):
        randsize = 100
        torch.use_deterministic_algorithms(True)
        tensora = torch.randn(64, 3, 64, 64, dtype=torch.float, device="npu:0")
        tensorsum = torch.sum(tensora)
        for i in range(randsize):
            res = torch.sum(tensora)
            self.assertEqual(tensorsum, res)

    @graph_mode
    def test_npu_setDeterministicInFalse(self):
        randsize = 100
        torch.use_deterministic_algorithms(False)
        m = torch.nn.LogSoftmax(dim=1)
        dim_n, dim_c = 5, 4
        conv = torch.nn.Conv2d(16, dim_c, (3, 3))
        data = m(conv(torch.randn(dim_n, 16, 10, 10)))
        target = torch.empty(dim_n, 8, 8, dtype=torch.long).random_(0, dim_c)

        data_npu = data.to("npu")
        target_npu = target.to("npu")
        target_npu = target_npu.to(torch.int32)
        npu_output = self.npu_op_exec(data_npu, target_npu, "mean")
        index =0
        for i in range(randsize):
            res = self.npu_op_exec(data_npu, target_npu, "mean")
            if  res == npu_output:
                index = index+1
        self.assertNotEqual(index, 100)
        
if __name__ == "__main__":
    run_tests()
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

class TorchDeterministicApiTestCase(TestCase):

    def test_npu_setDeterministic(self):
        torch.use_deterministic_algorithms(True)
        res = torch.are_deterministic_algorithms_enabled()
        self.assertEqual(res, True)

        torch.use_deterministic_algorithms(False)
        res = torch.are_deterministic_algorithms_enabled()
        self.assertEqual(res, False)

    
    def test_npu_setDeterministicInTrue(self):
        randSize = 100
        torch.use_deterministic_algorithms(True)
        tensora = torch.randn(64,3,64,64,dtype=torch.float,device="npu:0")
        tensorSum = torch.sum(tensora)
        index =0
        for i in range(randSize):
            res = torch.sum(tensora)
            if  res == tensorSum:
                index = index+1

        self.assertEqual(index, 100)
       
    def test_npu_setDeterministicInFalse(self):
        randSize = 100
        torch.use_deterministic_algorithms(False)
        tensora = torch.randn(64,3,64,64,dtype=torch.float,device="npu:0")
        tensorSum = torch.sum(tensora)
        index =0
        for i in range(randSize):
            res = torch.sum(tensora)
            if  res == tensorSum:
                index = index+1
                
        self.assertNotEqual(index, 100)
        
if __name__ == "__main__":
    run_tests()

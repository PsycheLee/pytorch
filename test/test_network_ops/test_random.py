# Copyright (c) 2022 Huawei Technologies Co., Ltd
# Copyright (c) 2022, Facebook CORPORATION. 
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

import itertools
import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.decorator import Dtypes, instantiate_tests


@instantiate_tests
class TestRandom(TestCase):

    @Dtypes(torch.int32, torch.int64, torch.float, torch.float16)
    def test_random_1D(self, dtype):
        size = 20
        # the dtype of 'to' is int, so its max value is the max of int64
        if dtype == torch.float:
            to_inc = torch.iinfo(torch.int64).max
        elif dtype == torch.float16:
            to_inc = 65504
        else:
            to_inc = torch.iinfo(dtype).max

        t = torch.empty(size, dtype=dtype, device="cpu").to("npu")
        t.random_()
        self.assertTrue(0 <= t.to(torch.double).min() <= to_inc)
        self.assertTrue(0 <= t.to(torch.double).max() <= to_inc)

    @Dtypes(torch.int32, torch.int64, torch.float, torch.float16)
    def test_random_2D(self, dtype):
        size = [10,8]
        t = torch.empty(size, dtype=dtype, device="cpu").to("npu")
        from_ = 0
        to_ = 999
        t.random_(to_)
        self.assertTrue(from_ <= t.to(torch.double).min() <= to_)
        self.assertTrue(from_ <= t.to(torch.double).max() <= to_)

    @Dtypes(torch.int32, torch.int64, torch.float, torch.float16)
    def test_random_3D(self, dtype):
        size = [10,8,7]
        t = torch.empty(size, dtype=dtype, device="cpu").to("npu")
        from_ = -200
        to_ = 80
        t.random_(from_, to_)
        self.assertTrue(from_ <= t.to(torch.double).min() <= to_)
        self.assertTrue(from_ <= t.to(torch.double).max() <= to_)

    @Dtypes(torch.int32, torch.int64, torch.float, torch.float16)
    def test_random_4D(self, dtype):
        size = [10,8,7,5]
        t = torch.empty(size, dtype=dtype, device="cpu").to("npu")
        from_ = 850
        to_ = 999
        t.random_(from_, to_)
        self.assertTrue(from_ <= t.to(torch.double).min() <= to_)
        self.assertTrue(from_ <= t.to(torch.double).max() <= to_)

    @Dtypes(torch.int32, torch.int64, torch.float, torch.float16)
    def test_random_5D(self, dtype):
        size = [10,8,7,5,2]
        t = torch.empty(size, dtype=dtype, device="cpu").to("npu")
        from_ = -700
        to_ = -400
        t.random_(from_, to_)
        self.assertTrue(from_ <= t.to(torch.double).min() <= to_)
        self.assertTrue(from_ <= t.to(torch.double).max() <= to_)

if __name__ == "__main__":
    run_tests()
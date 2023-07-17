# Copyright (c) 2023, Huawei Technologies.All rights reserved.
# Copyright (c) 2019, Facebook CORPORATION.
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


class TestOption(TestCase):

    def test_option_1(self):
        option = {"ACL_PRECISION_MODE" : "allow_fp32_to_fp16"}
        torch.npu.set_option(option)

    def test_option_2(self):
        option = {"ACL_OP_SELECT_IMPL_MODE" : "high_precision"}
        torch.npu.set_option(option)

    def test_option_3(self):
        option = {"ACL_OPTYPELIST_FOR_IMPLMODE" : "Conv2d"}
        torch.npu.set_option(option)

    def test_option_4(self):
        option = {"ACL_OP_DEBUG_LEVEL" : "2"}
        torch.npu.set_option(option)

    def test_option_5(self):
        option = {"ACL_OP_COMPILER_CACHE_MODE" : "enable"}
        torch.npu.set_option(option)

    def test_option_6(self):
        option = {"ACL_DEBUG_DIR" : "test1"}
        torch.npu.set_option(option)

    def test_option_7(self):
        option = {"ACL_OP_COMPILER_CACHE_DIR" : "test"}
        torch.npu.set_option(option)

    def test_option_8(self):
        option = {"ACL_AICORE_NUM" : "1"}
        torch.npu.set_option(option)

    def test_option_9(self):
        option = {"ACL_PRECISION_MODE" : "500"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            print("ACL_PRECISION_MODE out of range")

    def test_option_10(self):
        option = {"ACL_OP_SELECT_IMPL_MODE" : "100"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            print("ACL_OP_SELECT_IMPL_MODE out of range")

    def test_option_11(self):
        option = {"ACL_OP_DEBUG_LEVEL" : "300"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            print("ACL_OP_DEBUG_LEVEL out of range")

    def test_option_12(self):
        option = {"ACL_OP_COMPILER_CACHE_MODE" : "2"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            print("ACL_OP_COMPILER_CACHE_MODE out of range")

    def test_option_13(self):
        option = {"ACL_AICORE_NUM" : "at"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            print("ACL_AICORE_NUM out of range")

if __name__ == "__main__":
    run_tests()

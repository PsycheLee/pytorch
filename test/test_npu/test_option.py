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

    def check_option(self, option) -> bool:
        success = True
        try:
            torch.npu.set_option(option)
        except:
            success = False
        finally:
            return success

    def test_option_pm(self):
        option = {"ACL_PRECISION_MODE" : "allow_fp32_to_fp16"}
        self.assertTrue(self.check_option(option))


    def test_option_osim(self):
        option = {"ACL_OP_SELECT_IMPL_MODE" : "high_precision"}
        self.assertTrue(self.check_option(option))

    def test_option_ofi(self):
        option = {"ACL_OPTYPELIST_FOR_IMPLMODE" : "Conv2d"}
        self.assertTrue(self.check_option(option))

    def test_option_odl(self):
        option = {"ACL_OP_DEBUG_LEVEL" : "2"}
        self.assertTrue(self.check_option(option))

    def test_option_occm(self):
        option = {"ACL_OP_COMPILER_CACHE_MODE" : "enable"}
        self.assertTrue(self.check_option(option))

    def test_option_dd(self):
        option = {"ACL_DEBUG_DIR" : "test1"}
        self.assertTrue(self.check_option(option))

    def test_option_occd(self):
        option = {"ACL_OP_COMPILER_CACHE_DIR" : "test"}
        self.assertTrue(self.check_option(option))

    def test_option_an(self):
        option = {"ACL_AICORE_NUM" : "1"}
        self.assertTrue(self.check_option(option))

    def test_option_pme(self):
        option = {"ACL_PRECISION_MODE" : "500"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            self.assertTrue("ACL_PRECISION_MODE" in str(err))

    def test_option_osime(self):
        option = {"ACL_OP_SELECT_IMPL_MODE" : "100"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            self.assertTrue("ACL_OP_SELECT_IMPL_MODE" in str(err))

    def test_option_dle(self):
        option = {"ACL_OP_DEBUG_LEVEL" : "300"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            self.assertTrue("ACL_OP_DEBUG_LEVEL" in str(err))

    def test_option_occme(self):
        option = {"ACL_OP_COMPILER_CACHE_MODE" : "2"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            self.assertTrue("ACL_OP_COMPILER_CACHE_MODE" in str(err))

    def test_option_ane(self):
        option = {"ACL_AICORE_NUM" : "at"}
        try:
            torch.npu.set_option(option)
        except ValueError as err:
            self.assertTrue("ACL_AICORE_NUM" in str(err))

if __name__ == "__main__":
    run_tests()

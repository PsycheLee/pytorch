# Copyright (c) 2023, Huawei Technologies.All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain data copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import torch
import torch.utils.cpp_extension as TorchExtension
import torch.testing._internal.common_utils as common

import torch_npu
from torch_npu.utils.cpp_extension import BISHENG_CPP_HOME


try:
    import torch_test_cpp_extension.npu as npu_extension
except ImportError as e:
    raise RuntimeError(
        "test_cpp_extensions_aot.py cannot be invoked directly. Run "
        "`python run_cpp_test.py` instead.") from e


class TestCppExtensionAOT(common.TestCase):
    """Tests ahead-of-time cpp extensions

    # NOTE: run_test.py's test_cpp_extensions_aot_ninja target
    # also runs this test case, but with ninja enabled. If you are debugging
    # a test failure here from the CI, check the logs for which target
    # (test_cpp_extensions_aot_no_ninja vs test_cpp_extensions_aot_ninja)
    # failed.
    # """
    @unittest.skipIf(BISHENG_CPP_HOME is None, "BISHENG_CPP_HOME nor found")
    def test_bisheng_extension(self):
        import torch_test_cpp_extension.bisheng as bisheng_extension
        x = torch.randn(4, 4).npu()
        z = bisheng_extension.relu_forward(x)
        self.assertEqual(z.cpu(), torch.relu(x).cpu())

        input_grad = torch.randn(4, 4).npu()
        output_grad = bisheng_extension.relu_backward(input_grad, x)
        real_grad = input_grad * torch.where(x <= 0., torch.zeros_like(x), torch.ones_like(x))
        self.assertEqual(output_grad.cpu(), real_grad.cpu())

        y = torch.randn(4, 4).npu()
        z = bisheng_extension.bscpp_add(x, y)
        self.assertEqual(z.cpu(), (x + y).cpu())

    def test_npu_extension(self):
        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        z = npu_extension.tanh_add(x, y)
        self.assertEqual(z, x.tanh() + y.tanh())

        z = npu_extension.tanh_add(x.npu(), y.npu())
        expect_out = x.npu().tanh() + y.npu().tanh()
        self.assertEqual(z.cpu(), expect_out.cpu())

        npu_z = npu_extension.npu_add(x.npu(), y.npu())
        self.assertEqual(npu_z.cpu().numpy(), (x + y).numpy())


if __name__ == "__main__":
    common.run_tests()

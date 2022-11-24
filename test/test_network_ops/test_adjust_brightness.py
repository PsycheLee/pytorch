# Copyright (c) 2022, Huawei Technologies.All rights reserved.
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
import numpy as np
from torchvision.transforms import functional

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor

class TestAdjustBrightness(TestCase):
    def cpu_op_exec(self, images, factor):
        res = functional.adjust_brightness(images, factor)
        return res.numpy()

    def npu_op_exec(self, images, factor):
        out = torch_npu.npu_adjust_brightness(images.npu(), factor.npu())
        out = out.to("cpu")
        return out.detach().numpy()

    def test_adjust_brightness(self):
        format_list = [0]
        images_list = [
            [3, 100, 200], [10, 3, 20, 30], [2, 3, 100, 200], [3, 2, 3, 10, 20]
        ]
        factor_list = [0.5, 1, 2, 2.5]
        shape_format = [
            [[np.uint8, k, i], j] for i in images_list for j in factor_list for k in format_list
        ]
        for item in shape_format:
            factor = torch.from_numpy(np.array([item[1]], dtype=np.float32))
            cpu_images, npu_images= create_common_tensor(item[0], 0, 255)
            npu_output = self.npu_op_exec(npu_images, factor)
            cpu_output = self.cpu_op_exec(cpu_images, factor)
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()
    
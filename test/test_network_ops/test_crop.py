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


import os
import torch
import torch_npu
import numpy as np
from torchvision.transforms import functional

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor

class TestCrop(TestCase):
    def cpu_op_exec(self, images, size, axis, offsets):
        res = functional.crop(images, size[axis], size[axis+1], offsets[axis], offsets[axis+1])
        return res.numpy()

    def npu_op_exec(self, images, size, axis, offsets):
        out = torch_npu.npu_crop(images.npu(), size.npu(), axis, offsets)
        out = out.to("cpu")
        return out.detach().numpy()

    def test_crop(self):
        npu_device = os.environ.get('SET_NPU_DEVICE')
        if npu_device is None:
            npu_device = "npu:0"
        else:
            npu_device = f"npu:{npu_device}"
        torch.npu.set_device(npu_device)

        image = np.random.uniform(0, 1, size=[1, 10 ,10]).astype(np.float32)
        cpu_tensor = torch.from_numpy(image)
        npu_tensor = torch.from_numpy(image).to(npu_device)
        size = np.random.uniform(0, 1, size=[1, 0 , 0]).astype(np.float32)
        cpu_size = torch.from_numpy(size)
        npu_size = torch.from_numpy(size).to(npu_device)
        axis = -2
        offsets = [5, 5]
        cpu_output = self.cpu_op_exec(cpu_tensor, cpu_size.shape, axis, offsets)
        npu_output = self.npu_op_exec(npu_tensor, npu_size, axis, offsets)
        self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()
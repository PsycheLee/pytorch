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
import numpy as np
import torch_npu
from torchvision.transforms import functional

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestNormalize(TestCase):
    def cpu_op_exec(self, images, mean, variance, dtype):
        if images.dtype == torch.uint8:
            images = images.float()
        res = functional.normalize(images, mean, variance)
        if dtype == torch.float:
            res = res.float()
        else:
            res = res.half()
        return res.numpy()

    def cpu_op_exec_(self, images, mean, variance, dtype):
        if images.dtype == torch.uint8:
            images = images.float()
        res = functional.normalize(images, mean, variance, inplace=True)
        if dtype == torch.float:
            res = res.float()
        else:
            res = res.half()
        return res.numpy()    

    def npu_op_exec(self, images, mean, variance, dtype):
        out = torch_npu.npu_normalize(images, mean, variance, dtype)
        out = out.to("cpu")
        return out.detach().numpy()
    
    def npu_op_exec_(self, images, mean, variance, dtype):
        out = torch_npu.npu_normalize_(images, mean, variance, dtype)
        out = out.to("cpu")
        return out.detach().numpy()

    def test_normalize_float32(self):
        shape_format = [
                [[np.float32, 0, (4, 3, 5, 3)], torch.float16],
                [[np.float32, 0, (3, 3, 6, 4)], torch.float16],
                [[np.float32, 0, (6, 3, 3, 2)], torch.float16],
                [[np.float32, 0, (4, 3, 8, 6)], torch.float],
                [[np.float32, 0, (3, 3, 3, 5)], torch.float],
                [[np.float32, 0, (2, 3, 4, 6)], torch.float],
                [[np.float32, 0, (6, 3, 2, 3)], torch.float],
        ]
        mean = [0.485, 0.456, 0.406]
        variance = [0.229, 0.224, 0.225]
        for item in shape_format:
            cpu_images, npu_images = create_common_tensor(item[0], 0, 100)
            npu_output = self.npu_op_exec(npu_images, mean, variance, dtype=item[1])
            cpu_output = self.cpu_op_exec(cpu_images, mean, variance, dtype=item[1])
            self.assertEqual(cpu_output, npu_output)

    def test_normalize_float32_(self):
        shape_format = [
                [[np.float32, 0, (3, 5, 3)], torch.float],
                [[np.float32, 0, (3, 6, 4)], torch.float],
                [[np.float32, 0, (3, 3, 2)], torch.float],
                [[np.float32, 0, (4, 3, 8, 6)], torch.float],
                [[np.float32, 0, (3, 3, 3, 5)], torch.float],
                [[np.float32, 0, (2, 3, 4, 6)], torch.float],
                [[np.float32, 0, (6, 3, 2, 3)], torch.float],
        ]
        mean = [0.485, 0.456, 0.406]
        variance = [0.229, 0.224, 0.225]
        for item in shape_format:
            cpu_images, npu_images = create_common_tensor(item[0], 0, 100)
            npu_output = self.npu_op_exec(npu_images, mean, variance, dtype=item[1])
            cpu_output = self.cpu_op_exec(cpu_images, mean, variance, dtype=item[1])
            self.assertEqual(cpu_output, npu_output)

    def test_normalize_float16(self):
        shape_format = [
                [[np.float16, 0, (4, 3, 5, 3)], torch.float16],
                [[np.float16, 0, (3, 3, 6, 4)], torch.float16],
                [[np.float16, 0, (6, 3, 3, 2)], torch.float16],
                [[np.float16, 0, (4, 3, 8, 6)], torch.float],
                [[np.float16, 0, (3, 3, 3, 5)], torch.float],
                [[np.float16, 0, (2, 3, 4, 6)], torch.float],
                [[np.float16, 0, (6, 3, 2, 3)], torch.float],
        ]
        mean = [0.485, 0.456, 0.406]
        variance = [0.229, 0.224, 0.225]
        for item in shape_format:
            cpu_images, npu_images = create_common_tensor(item[0], 0, 100)
            npu_output = self.npu_op_exec(npu_images, mean, variance, dtype=item[1])
            cpu_output = self.cpu_op_exec(cpu_images, mean, variance, dtype=item[1])
            self.assertEqual(cpu_output, npu_output)

    def test_normalize_uint8(self):
        shape_format = [
                [[np.uint8, 0, (4, 3, 5, 3)], torch.float16],
                [[np.uint8, 0, (3, 3, 6, 4)], torch.float16],
                [[np.uint8, 0, (6, 3, 3, 2)], torch.float16],
                [[np.uint8, 0, (4, 3, 8, 6)], torch.float],
                [[np.uint8, 0, (3, 3, 3, 5)], torch.float],
                [[np.uint8, 0, (2, 3, 4, 6)], torch.float],
                [[np.uint8, 0, (6, 3, 2, 3)], torch.float],
        ]
        mean = [0.485, 0.456, 0.406]
        variance = [0.229, 0.224, 0.225]
        for item in shape_format:
            cpu_images, npu_images = create_common_tensor(item[0], 0, 100)
            npu_output = self.npu_op_exec(npu_images, mean, variance, dtype=item[1])
            cpu_output = self.cpu_op_exec(cpu_images, mean, variance, dtype=item[1])
            self.assertEqual(cpu_output, npu_output)

    def test_normalize_none_dtype(self):
        shape_format = [
                [[np.float32, 0, (3, 5, 3)], torch.float],
                [[np.float16, 0, (3, 6, 4)], torch.float],
                [[np.uint8, 0, (3, 3, 2)], torch.float],
                [[np.float32, 0, (4, 3, 8, 6)], torch.float],
                [[np.float16, 0, (3, 3, 3, 5)], torch.float],
                [[np.uint8, 0, (2, 3, 4, 6)], torch.float],
                [[np.uint8, 0, (6, 3, 2, 3)], torch.float],
        ]
        mean = [0.485, 0.456, 0.406]
        variance = [0.229, 0.224, 0.225]
        for item in shape_format:
            cpu_images, npu_images = create_common_tensor(item[0], 0, 100)
            npu_output = self.npu_op_exec(npu_images, mean, variance, dtype=item[1])
            out = torch_npu.npu_normalize(npu_images, mean, variance)
            out = out.to("cpu")
            cpu_output = self.cpu_op_exec(cpu_images, mean, variance, dtype=item[1])
            self.assertEqual(cpu_output, out)

    def test_normalize_3d(self):
        shape_format = [
                [[np.float32, 0, (3, 5, 3)], torch.float],
                [[np.float32, 0, (3, 6, 4)], torch.float16],
                [[np.float16, 0, (3, 3, 2)], torch.float],
                [[np.float16, 0, (3, 8, 6)], torch.float16],
                [[np.uint8, 0, (3, 3, 5)], torch.float],
                [[np.uint8, 0, (3, 4, 6)], torch.float],
                [[np.uint8, 0, (3, 2, 3)], torch.float16],
        ]
        mean = [0.485, 0.456, 0.406]
        variance = [0.229, 0.224, 0.225]
        for item in shape_format:
            cpu_images, npu_images = create_common_tensor(item[0], 0, 100)
            npu_output = self.npu_op_exec(npu_images, mean, variance, dtype=item[1])
            cpu_output = self.cpu_op_exec(cpu_images, mean, variance, dtype=item[1])
            self.assertEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()
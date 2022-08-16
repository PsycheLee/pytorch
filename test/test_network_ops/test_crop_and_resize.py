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

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestCropAndResize(TestCase):
    def shape_error(self, npu_output, boxes, crop_size):
        error_name = "result error"
        if npu_output.dtype != boxes.dtype:
            self.fail(error_name)
        if npu_output.shape[0] != boxes.shape[0]:
            self.fail(error_name)
        if npu_output.shape[2] != crop_size[0] or npu_output.shape[3] != crop_size[1]:
            self.fail(error_name)

    def test_crop_and_resize(self, device="npu"):
        def create_npu_tensor(item, minValue, maxValue):
            dtype = item[0]
            npu_format = item[1]
            shape = item[2]
            input1 = np.random.uniform(minValue, maxValue, shape).astype(dtype)
            npu_input = torch.from_numpy(input1).npu()
            if npu_format != -1:
                npu_input = torch_npu.npu_format_cast(npu_input, npu_format)
            return npu_input

        npu_input1 = create_npu_tensor([np.uint8, 0, (1, 3, 224, 224)], 0, 255)
        boxes = torch.tensor([[0.3,0,1,1],[0.2,0.6,1.3,0.9]], dtype=torch.float32)
        box_index = [0, 0]
        crop_size = [200, 100]
        npu_output = torch_npu.crop_and_resize(npu_input1,
                                               boxes=boxes, box_index=box_index,
                                               crop_size=crop_size)
        
        self.shape_error(npu_output, boxes, crop_size)


if __name__ == "__main__":
    run_tests()
# Copyright (c) 2023 Huawei Technologies Co., Ltd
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

import numpy as np
import torch

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class testMoeGatingTopKSoftmax(TestCase):
    def supported_op_exec(self, gating, finished_opt=None, k=1):
        def softmax_func(x, axis=None):
            is_fp16 = x.dtype == np.float16
            x = x.astype(np.float32)
            x_max = x.max(axis=-1, keepdims=True)
            x_sub = x - x_max
            y = np.exp(x_sub)
            x_sum = y.sum(axis=-1, keepdims=True)
            ans = y / x_sum
            if is_fp16:
                ans = ans.astype(np.float16)
                x_max = x_max.astype(np.float16)
                x_sum = x_sum.astype(np.float16)
            return ans, x_max, x_sum 
        
        gating = gating.numpy()
        num_expert = gating.shape[-1]
        if finished_opt is None:
            pass 
        else:
            finished_opt = finished_opt.numpy()
        softmax, _, _ = softmax_func(gating, -1)
        indices = np.argsort(-softmax, axis=-1, kind='stable')
        indices = indices[:, :k].astype(np.int32)

        out = np.take_along_axis(softmax, indices, axis=-1)

        if finished_opt is not None:
            finished = finished_opt.reshape(finished_opt.shape[0], 1)
            finished = np.tile(finished, (1, k))
            indices = np.where(finished, num_expert, indices)
        source_row = np.arange(indices.shape[0] * indices.shape[1]).reshape(indices.shape[1], indices.shape[0]).transpose(1, 0).astype(np.int32)

        # output = torch.from_numpy(out)
        # indices_out = torch.from_numpy(indices)
        # source_row_out = torch.from_numpy(source_row)

        return [out, indices, source_row]

    def custom_op_exec(self, fating, finished=None, k=1):
        output, indices_out, source_row_out = torch_npu.npu_moe_gating_top_k_softmax(fating, finished, k)
        return [output.cpu().numpy(), indices_out.cpu().numpy(), source_row_out.cpu().numpy()]

    def test_fast_gelu_float32(self, device="npu"):
        item = [np.float32, 0, [48, 32]]
        cpu_input, npu_input = create_common_tensor(item, 0, 100)

        supported_output = self.supported_op_exec(cpu_input, k=16)
        custom_output = self.custom_op_exec(npu_input, k=16)
        self.assertRtolEqual(supported_output[0], custom_output[0])
        self.assertRtolEqual(supported_output[1], custom_output[1])
        self.assertRtolEqual(supported_output[2], custom_output[2])

    def test_fast_gelu_float16(self, device="npu"):
        item = [np.float16, 0, [48, 32]]
        cpu_input, npu_input = create_common_tensor(item, 0, 100)

        supported_output = self.supported_op_exec(cpu_input, k=16)
        custom_output = self.custom_op_exec(npu_input, k=16)
        self.assertRtolEqual(supported_output[0], custom_output[0])
        self.assertRtolEqual(supported_output[1], custom_output[1])
        self.assertRtolEqual(supported_output[2], custom_output[2])

    # def test_fast_gelu_bfloat16(self, device="npu"):
    #     item = [np.bfloat16, 0, [48, 32]]
    #     _, npu_input = create_common_tensor(item, 0, 100)

    #     supported_output = self.supported_op_exec(npu_input)
    #     custom_output = self.custom_op_exec(npu_input, k)
    #     self.assertRtolEqual(supported_output, custom_output)

    def test_fast_gelu_with_finished_float32(self, device="npu"):
        item = [np.float32, 0, [48, 32]]
        cpu_input, npu_input = create_common_tensor(item, 0, 100)
        item_finished = [np.bool, 0, [48]]
        cpu_finished, npu_finished = create_common_tensor(item_finished, 0, 2)

        supported_output = self.supported_op_exec(cpu_input, cpu_finished, k=16)
        custom_output = self.custom_op_exec(npu_input, npu_finished, k=16)
        self.assertRtolEqual(supported_output[0], custom_output[0])
        self.assertRtolEqual(supported_output[1], custom_output[1])
        self.assertRtolEqual(supported_output[2], custom_output[2])

if __name__ == "__main__":
    run_tests()

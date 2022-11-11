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


class TestFusedAttentionScore(TestCase):
    def cpu_op_exec(self, query_layer, key_layer, value_layer, attention_mask, scale, keep_prob, cw):
        query_layer.requires_grad = True
        key_layer.requires_grad = True
        value_layer.requires_grad = True

        # attention_score ori forward
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attn_scores = torch.add(attention_mask, attention_scores, alpha=scale)
        attn_probs_softmax = torch.nn.functional.softmax(attn_scores.float(), dim=-1).half()
        p = 1 - keep_prob
        drop = torch.nn.DropoutWithByteMask(p=p).npu()
        attn_probs = drop(attn_probs_softmax.npu()).cpu()
        context_layer = torch.matmul(attn_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (cw,)
        context_layer = context_layer.view(new_context_layer_shape)

        # loss
        loss = context_layer.mean()
        # backward
        loss.backward()

        return context_layer.detach(), attn_probs_softmax.detach(), query_layer.grad, key_layer.grad, value_layer.grad

    def npu_op_exec_forward(self, query_layer, key_layer, value_layer, attention_mask, scale, keep_prob):
        context_layer, attn_probs_softmax = torch_npu.npu_fused_attention_score(
            query_layer, key_layer, value_layer, attention_mask, scale, keep_prob)
        return context_layer.cpu(), attn_probs_softmax.cpu()

    def npu_op_exec_backward(self, query_layer, key_layer, value_layer, attention_mask, scale, keep_prob):
        query_layer.requires_grad = True
        key_layer.requires_grad = True
        value_layer.requires_grad = True

        # npu_attention_score forward
        context_layer, attn_probs_softmax = torch_npu.npu_fused_attention_score(
            query_layer, key_layer, value_layer, attention_mask, scale, keep_prob)

        # loss
        loss = context_layer.mean()
        # backward
        loss.backward()

        return context_layer.detach().cpu(), attn_probs_softmax.detach().cpu(), \
            query_layer.grad.cpu(), key_layer.grad.cpu(), value_layer.grad.cpu()

    def test_fused_attention_score(self):
        shape_format = [
            [[np.float16, 0, [32, 1, 384, 64]], [np.int64, 0, [32, 1, 384, 384]], 0.125],
            [[np.float16, 29, [32, 1, 384, 64]], [np.int64, 29, [32, 1, 384, 384]], 0.125],
            [[np.float16, 0, [32, 1, 512, 64]], [np.int64, 0, [32, 1, 512, 512]], 0.125],
            [[np.float16, 29, [32, 1, 512, 64]], [np.int64, 29, [32, 1, 512, 512]], 0.125],
        ]
        for item in shape_format:
            cpu_q, npu_q = create_common_tensor(item[0], -4, 4)
            cpu_k, npu_k = create_common_tensor(item[0], -4, 4)
            cpu_v, npu_v = create_common_tensor(item[0], -4, 4)
            cpu_mask, npu_mask = create_common_tensor(item[1], -10000, 0)
            cpu_mask = cpu_mask.half()
            npu_mask = npu_mask.half()
            scale = 0.125
            keep_prob = 0.8
            cw = item[0][2][1] * item[0][2][3]
            cpu_attention_score, cpu_softmax_output, _, _, _ = self.cpu_op_exec(
                cpu_q, cpu_k, cpu_v, cpu_mask, scale, keep_prob, cw)
            npu_attention_score, npu_softmax_output = self.npu_op_exec_forward(
                npu_q, npu_k, npu_v, npu_mask, scale, keep_prob)
            self.assertRtolEqual(cpu_attention_score, npu_attention_score)
            self.assertRtolEqual(cpu_softmax_output, npu_softmax_output)

    def test_fused_attention_score_backward(self):
        shape_format = [
            [[np.float16, 0, [32, 1, 384, 64]], [np.int64, 0, [32, 1, 384, 384]], 0.125],
            [[np.float16, 29, [32, 1, 384, 64]], [np.int64, 29, [32, 1, 384, 384]], 0.125],
            [[np.float16, 0, [32, 1, 512, 64]], [np.int64, 0, [32, 1, 512, 512]], 0.125],
            [[np.float16, 29, [32, 1, 512, 64]], [np.int64, 29, [32, 1, 512, 512]], 0.125],
        ]
        for item in shape_format:
            cpu_q, npu_q = create_common_tensor(item[0], -4, 4)
            cpu_k, npu_k = create_common_tensor(item[0], -4, 4)
            cpu_v, npu_v = create_common_tensor(item[0], -4, 4)
            cpu_mask, npu_mask = create_common_tensor(item[1], -10000, 0)
            cpu_mask = cpu_mask.half()
            npu_mask = npu_mask.half()
            scale = 0.125
            keep_prob = 0.8
            cw = item[0][2][1] * item[0][2][3]
            cpu_attention_score, cpu_softmax_output, cpu_query_dx, cpu_key_dw, cpu_value_dw = self.cpu_op_exec(
                cpu_q, cpu_k, cpu_v, cpu_mask, scale, keep_prob, cw)
            npu_attention_score, npu_softmax_output, npu_query_dx, npu_key_dw, npu_value_dw = self.npu_op_exec_backward(
                npu_q, npu_k, npu_v, npu_mask, scale, keep_prob)
            self.assertRtolEqual(cpu_attention_score, npu_attention_score)
            self.assertRtolEqual(cpu_softmax_output, npu_softmax_output)
            self.assertRtolEqual(cpu_query_dx, npu_query_dx)
            self.assertRtolEqual(cpu_key_dw, npu_key_dw)
            self.assertRtolEqual(cpu_value_dw, npu_value_dw)


if __name__ == '__main__':
    run_tests()

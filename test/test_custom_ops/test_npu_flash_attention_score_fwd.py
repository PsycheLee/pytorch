## Copyright (c) 2023 Huawei Technologies Co., Ltd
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

import torch

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

class TestFlashAttentionScoreFwd(TestCase):

    def supported_op_exec(self, q, k, v, query_transpose, key_transpose, scale, 
                          keep_prob, is_transpose_out,
                          drop_mask=None, padding_mask=None, atten_mask=None):
        if key_transpose is True:
            attention_scores = torch.matmul(q, k.transpose(-1, -2))
        else:
            attention_scores = torch.matmul(q, k)
        if padding_mask is None or atten_mask is None:
            attn_scores = attention_scores * scale
        else:
            attn_scores = atten_mask + padding_mask + attention_scores * scale
        softmax_out = torch.nn.functional.softmax(attn_scores, dim=-1)
        value_max = torch.max(attn_scores, dim=-1)[1]
        value_max = torch.reshape(value_max, (value_max.shape[0], value_max.shape[1], value_max.shape[2], 1))
        value_max = value_max.expand(value_max.shape[0], value_max.shape[1], value_max.shape[2], attn_scores.shape[3])
        exp_value = torch.sub(attn_scores, value_max)
        exp_value = torch.exp(exp_value)
        softmax_max = torch.max(exp_value, dim=-1)[1]
        softmax_max = torch.reshape(softmax_max, (softmax_max.shape[0], softmax_max.shape[1], softmax_max.shape[2], 1))
        softmax_sum = torch.sum(exp_value, dim=-1)
        softmax_sum = torch.reshape(softmax_sum, (softmax_sum.shape[0], softmax_sum.shape[1], softmax_sum.shape[2], 1))
        softmax_sum = \
            torch.broadcast_to(softmax_sum, (softmax_sum.shape[0], softmax_sum.shape[1], softmax_sum.shape[2], 8))
        if (drop_mask is not None):
            drop_p = keep_prob
            attn_probs = torch_npu.npu_dropout_do_mask(softmax_out.npu(), drop_mask.npu(), drop_p)[0]
        else:
             attn_probs = softmax_out;
        context_layer = torch.matmul(attn_probs.npu(), v.npu())
        if is_transpose_out is True:
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
            new_context_layer_shape = (q.shape[0] * q.shape[2], q.shape[1] * q.shape[3])
            context_layer = context_layer.view(new_context_layer_shape)

        return context_layer.cpu(), softmax_max.cpu(), softmax_sum.cpu(), softmax_out.cpu()

    def custom_op_exec(self, q, k, v, query_transpose, key_transpose, scale, keep_prob,
                       is_transpose_out, drop_mask=None, padding_mask=None, atten_mask=None):
        if padding_mask is None or atten_mask is None:
            context_layer = torch_npu.npu_flash_attention_score(q, k, v, real_shift=None, 
                                                                drop_mask=drop_mask,
                                                                query_transpose=query_transpose,
                                                                key_transpose=key_transpose,
                                                                value_transpose=False,
                                                                scale=scale,
                                                                keep_prob=keep_prob,
                                                                is_transpose_out=is_transpose_out)
        else:
            context_layer = torch_npu.npu_flash_attention_score(q, k, v, real_shift=None,
                                                                drop_mask=drop_mask,
                                                                padding_mask=padding_mask, 
                                                                atten_mask=atten_mask,
                                                                query_transpose=query_transpose,
                                                                key_transpose=key_transpose,
                                                                value_transpose=False,
                                                                scale=scale,
                                                                keep_prob=keep_prob,
                                                                is_transpose_out=is_transpose_out)
        return context_layer[0].cpu()

    def test_npu_flash_attention_score_fwd(self):
        q = torch.randn(2, 2, 2, 64).uniform_(-5, 5).float().npu()
        k = torch.randn(q.shape[0], q.shape[1], q.shape[2], q.shape[3]).uniform_(-5, 5).float().npu()
        v = torch.randn(q.shape[0], q.shape[1], q.shape[2], q.shape[3]).uniform_(-5, 5).float().npu()
        padding_mask = torch.ones(q.shape[2]) * -10000.
        padding_mask[:6] = -0.
        padding_mask = padding_mask.expand(q.shape[0], 1, q.shape[2], q.shape[2]).float().npu()
        scale = 0.125
        keep_prob = 1
        device = torch.npu.current_device()
        drop_mask = torch_npu.npu_dropout_gen_mask((q.shape[0] * q.shape[1] * q.shape[2] * q.shape[2],),
                                                    p=keep_prob, dtype=torch.float32, device=device)
        drop_mask = drop_mask.npu()
        atten_mask = torch.ones(q.shape[2]) * 34.
        atten_mask[:6] = -0.
        atten_mask = atten_mask.expand(q.shape[0], 1, q.shape[2], q.shape[2]).float().npu()
        print("supported_op_exec start")
        supported_attention_score, supported_softmax_max, supported_softmax_sum, supported_softmax_output = \
            self.supported_op_exec(q, k, v, False, True, scale, keep_prob, False, drop_mask=drop_mask,
                                   padding_mask=padding_mask, atten_mask=atten_mask)
        custom_attention_score = \
            self.custom_op_exec(q, k, v, False, True, scale, keep_prob, 
                                False, drop_mask=drop_mask,
                                padding_mask=padding_mask, atten_mask=atten_mask)
        self.assertRtolEqual(supported_attention_score, custom_attention_score, prec16=0.006)
if __name__ == '__main__':
    run_tests()

# Copyright (c) 2020, Huawei Technologies.All rights reserved.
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

class TestFlashAttention(TestCase):

    def np_impl_attention_forward_backward(self, Q, K, V, attn_mask):
        # Q * K.T
        Q.requires_grad_(True)
        K.requires_grad_(True)
        V.requires_grad_(True)
        K1 = torch.permute(K, (0, 1, 3, 2))
        Sim = torch.matmul(Q, K1)
        Sim = Sim * (Q.shape[-1] ** -0.5)
        # mask
        attn_mask = -10000.0 * attn_mask
        attn_mask = attn_mask.unsqueeze(1)
        Sim = Sim + attn_mask
        # softmax
        row_max = torch.max(Sim, -1, True)[0]
        Sim -= row_max
        Sim = Sim.float()
        Sim = torch.exp(Sim)
        row_sum = torch.sum(Sim, -1, True)
        P = Sim / row_sum
        P = P.half()
        # P * V
        O = torch.matmul(P, V)
        loss = O.mean()
        loss.backward()
        return O, row_sum, row_max, Q.grad, K.grad, V.grad

    def npu_op_exec_standard_data(self, Q, K, V, attn_mask):
        return self.np_impl_attention_forward_backward(Q, K, V, attn_mask)

    def npu_op_exec_forward(self, Q, K, V, dim_mask, att_mask, dropout_mask):
        y, l, m = torch.npu_flash_attention(Q, K, V, dim_mask, att_mask, dropout_mask)
        y = y.to("cpu").detach().numpy()
        l = l.to("cpu").detach().numpy()
        m = m.to("cpu").detach().numpy()
        return y, l, m

    def npu_op_exec_backward(self, Q, K, V, dim_mask, att_mask, dropout_mask):
        Q.requires_grad_(True)
        K.requires_grad_(True)
        V.requires_grad_(True)
        y, l, m = torch.npu_flash_attention(Q, K, V, dim_mask, att_mask, dropout_mask)
        loss = y.mean()
        loss.backward()
        nq_grad = Q.grad
        nk_grad = K.grad
        nv_grad = V.grad
        return nq_grad, nk_grad, nv_grad

    def test_flash_attention_forward(self):
        item = [np.float16, 2, [4, 8, 256, 80]]
        _, npu_input_q = create_common_tensor(item, 0, 1)
        _, npu_input_k = create_common_tensor(item, 0, 1)
        _, npu_input_v = create_common_tensor(item, 0, 1)
        batch_size, q_seq_len, k_seq_len = npu_input_q.size(0), npu_input_q.size(2), npu_input_k.size(2)
        att_mask = 1.0 - np.tril(np.ones(shape=(1, q_seq_len, k_seq_len), dtype=np.float16))
        npu_input_att_mask = torch.from_numpy(att_mask).npu()

        d = npu_input_q.size(-1)
        a = [1 for _ in range(d)]
        npu_input_dim_mask = torch.Tensor(a).to(torch.int8).npu()
        dropout_mask = np.ones(shape=(batch_size, q_seq_len, k_seq_len), dtype=np.float16)
        npu_input_dropout_mask = torch.from_numpy(dropout_mask).npu()

        y_standard, l_standard, m_standard, _, _, _ = self.npu_op_exec_standard_data(npu_input_q, 
            npu_input_k, npu_input_v, npu_input_att_mask)

        l_standard = l_standard.squeeze()
        m_standard = m_standard.squeeze()

        y_output_npu, l_output_npu, m_output_npu = self.npu_op_exec_forward(npu_input_q, npu_input_k,
            npu_input_v, npu_input_dim_mask, npu_input_att_mask, npu_input_dropout_mask)
        
        self.assertRtolEqual(y_standard.cpu().detach().numpy(), y_output_npu)
        self.assertRtolEqual(l_standard.cpu().detach().numpy().astype(l_output_npu.dtype), l_output_npu)
        self.assertRtolEqual(m_standard.cpu().detach().numpy(), m_output_npu)

    def test_flash_attention_backward(self):
        item = [np.float16, 2, [4, 8, 256, 80]]
        _, npu_input_q = create_common_tensor(item, 0, 1)
        _, npu_input_k = create_common_tensor(item, 0, 1)
        _, npu_input_v = create_common_tensor(item, 0, 1)
        batch_size, q_seq_len, k_seq_len = npu_input_q.size(0), npu_input_q.size(2), npu_input_q.size(2)
        att_mask = 1.0 - np.tril(np.ones(shape=(1, q_seq_len, k_seq_len), dtype=np.float16))
        npu_input_att_mask = torch.from_numpy(att_mask).npu()

        d = npu_input_q.size(-1)
        a = [1 for _ in range(d)]
        npu_input_dim_mask = torch.Tensor(a).to(torch.int8).npu()
        dropout_mask = np.ones(shape=(batch_size, q_seq_len, k_seq_len), dtype=np.float16)
        npu_input_dropout_mask = torch.from_numpy(dropout_mask).npu()

        _, _, _, q_grad_standard, k_grad_standard, v_grad_standard = self.npu_op_exec_standard_data(npu_input_q, 
            npu_input_k, npu_input_v, npu_input_att_mask)
        
        q_output_grad, k_output_grad, v_output_grad = self.npu_op_exec_backward(npu_input_q, npu_input_k,
            npu_input_v, npu_input_dim_mask, npu_input_att_mask, npu_input_dropout_mask)
        
        self.assertRtolEqual(q_grad_standard.cpu().numpy(), q_output_grad.cpu().numpy())
        self.assertRtolEqual(k_grad_standard.cpu().numpy(), k_output_grad.cpu().numpy())
        self.assertRtolEqual(v_grad_standard.cpu().numpy(), v_output_grad.cpu().numpy())

if __name__ == "__main__":
    run_tests()

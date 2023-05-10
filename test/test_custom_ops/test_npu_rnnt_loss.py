# Copyright (c) 2023, Huawei Technologies.All rights reserved.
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
import torch.nn.functional as F

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestNpuRnntLoss(TestCase):
    def forward_pass(self, log_probs, labels, blank):
        T, U, _ = log_probs.shape
        alphas = np.zeros((T, U), dtype='f')

        for t in range(1, T):
            alphas[t, 0] = alphas[t-1, 0] + log_probs[t-1, 0, blank]

        for u in range(1, U):
            alphas[0, u] = alphas[0, u-1] + log_probs[0, u-1, labels[u-1]]
        for t in range(1, T):
            for u in range(1, U):
                no_emit = alphas[t-1, u] + log_probs[t-1, u, blank]
                emit = alphas[t, u-1] + log_probs[t, u-1, labels[u-1]]
                alphas[t, u] = np.logaddexp(emit, no_emit)

        loglike = alphas[T-1, U-1] + log_probs[T-1, U-1, blank]
        return alphas, loglike

    def backward_pass(self, log_probs, labels, blank):

        T, U, _ = log_probs.shape
        betas = np.zeros((T, U), dtype='f')
        betas[T-1, U-1] = log_probs[T-1, U-1, blank]

        for t in reversed(range(T-1)):
            betas[t, U-1] = betas[t+1, U-1] + log_probs[t, U-1, blank]

        for u in reversed(range(U-1)):
            betas[T-1, u] = betas[T-1, u+1] + log_probs[T-1, u, labels[u]]

        for t in reversed(range(T-1)):
            for u in reversed(range(U-1)):
                no_emit = betas[t+1, u] + log_probs[t, u, blank]
                emit = betas[t, u+1] + log_probs[t, u, labels[u]]
                betas[t, u] = np.logaddexp(emit, no_emit)

        return betas

    def compute_gradient(self, log_probs, alphas, betas, labels, blank):
        T, U, _ = log_probs.shape
        grads = np.full(log_probs.shape, -float("inf"))
        log_like = betas[0, 0]

        grads[T-1, U-1, blank] = alphas[T-1, U-1]

        grads[:T-1, :, blank] = alphas[:T-1, :] + betas[1:, :]
        for u, l in enumerate(labels):
            grads[:, u, l] = alphas[:, u] + betas[:, u+1]

        grads = -np.exp(grads + log_probs - log_like)
        return grads

    def transduce(self, log_probs, labels, blank=0):
        alphas, ll_forward = self.forward_pass(log_probs, labels, blank)
        betas = self.backward_pass(log_probs, labels, blank)
        grads = self.compute_gradient(log_probs, alphas, betas, labels, blank)
        return -ll_forward, grads

    def supported_op_exec(self, log_probs, labels, flen, glen, blank=0):
        grads = np.zeros_like(log_probs)
        costs = []
        for b in range(log_probs.shape[0]):
            t = int(flen[b])
            u = int(glen[b]) + 1
            ll, g = self.transduce(log_probs[b, :t, :u, :], labels[b, :u-1], blank)
            grads[b, :t, :u, :] = g
            costs.append(ll)
        return np.array(costs), grads

    def custom_op_exec(self, acts, labels, input_lengths, label_lengths):
        cost, grads = torch_npu.npu_rnnt_loss(acts, labels, input_lengths, label_lengths)
        return cost.cpu().detach(), grads.cpu().detach()
    
    def test_npu_rnnt_loss_float32(self):
        acts = [np.float32, 0, [1, 2, 3, 5]]
        _, npu_input = create_common_tensor(acts, 0.1, 0.9)
        labels = torch.tensor([[1, 2]], dtype = torch.int)
        input_lengths = torch.tensor([2], dtype = torch.int)
        label_lengths = torch.tensor([2], dtype = torch.int)

        acts = F.log_softmax(npu_input, dim=-1)

        npu_output_cost, npu_output_grads = self.custom_op_exec(acts.npu(), labels.npu(), 
                                                                input_lengths.npu(), label_lengths.npu())
        custom_output_cost, custom_output_grads = self.supported_op_exec(acts.detach().cpu().numpy(), 
                                                                         labels.cpu().numpy(), input_lengths.cpu().numpy(), label_lengths.cpu().numpy())
        self.assertRtolEqual(custom_output_cost, npu_output_cost.numpy())
        self.assertRtolEqual(custom_output_grads, npu_output_grads.numpy())


if __name__ == "__main__":
    run_tests()

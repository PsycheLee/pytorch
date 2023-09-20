import torch
import numpy as np
import torch_npu

import torch_npu.npu.utils as utils

from torch_npu.testing.testcase import TestCase, run_tests


class TestImgToTensor(TestCase):
    def test_incre_flash_attention_torch(self, q, k, v, head_dim, hidden_size, atten_mask):
        atten_s1 = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(head_dim)
        atten_s1 = atten_s1 + atten_mask
        atten_s1 = torch.max(atten_s1,
            torch.full((1, 1), torch.finfo(atten_s1.dtype).min, device = atten_s1.device))
        atten_s1 = torch.nn.functional.softmax(atten_s1, dim=-1, dtype=torch.float32).to(q.dtype))
        atten_s1 = torch.matmul(atten_s1, v)
        atten_s1 = atten_s1.reshape(1, 1, hidden_size)
        return atten_s1


    def test_incre_flash_attention_npu(self, q, k, v, head_dim, atten_mask):
        scale = 1 / math.sqrt(head_dim)
        return torch_npu.npu_incre_flash_attention(q, k, v, 32, "BSH", scale = scale, None, atten_mask)

    def test_op_exec(self)
        q = torch.randn(2, 1, 40 * 128, dtype=torch.float16.cpu())
        k = torch.randn(2, 2048, 40 * 128, dtype=torch.float16.cpu())
        v = torch.randn(2, 2048, 40 * 128, dtype=torch.float16.cpu())
        atten_mask = torch.where(atten_mask < 0, 1, 0).to(torch.float16)
        head_dim = 128
        hidden_size = 2048
        out_torch = self.test_incre_flash_attention_torch(q, k, v, head_dim, hidden_size, atten_mask)
        out_npu = self.test_incre_flash_attention_npu(q, k, v, head_dim, hidden_size, atten_mask)
        self.assertRtolEqual(out_torch, out_npu)

if __name__ == "__main__":
    run_tests()

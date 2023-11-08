import math
import unittest
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import get_npu_device


class TestNPUFlashAttention(TestCase):

    def supported_op_exec(self, query, key, value):
        qk = torch.matmul(query, key.transpose(2, 3))
        x_max = torch.max(qk, dim=-1, keepdims=True)[0]
        x_sub = qk.sub(x_max)
        y = torch.exp(x_sub)
        x_sum = y.sum(dim=-1, keepdims=True)
        softmax_res = y.div(x_sum)
        output = torch.matmul(softmax_res, value)
        return output, x_max, x_sum

    def custom_op_exec(self, query, key, value):
        return torch_npu.npu_fusion_attention(
            query, key, value, num_heads=32, input_layout="BNSD")

    @unittest.skipIf(DEVICE_NAME != 'Ascend910B',
        "OP `FlashAttention` is only supported on 910B, skip this ut for this device type!")
    def test_npu_flash_attention(self, device="npu"):
        query = torch.randn(1, 32, 2048, 128, dtype=torch.float16).npu()
        key = torch.randn(1, 32, 2048, 128, dtype=torch.float16).npu()
        value = torch.randn(1, 32, 2048, 128, dtype=torch.float16).npu()

        output, x_max, x_sum = self.supported_op_exec(query, key, value)
        attention_score, softmax_max, softmax_sum, softmax_out, seed, offset, numels = self.custom_op_exec(query, key, value)
        self.assertRtolEqual(output, attention_score)

if __name__ == "__main__":
    run_tests()
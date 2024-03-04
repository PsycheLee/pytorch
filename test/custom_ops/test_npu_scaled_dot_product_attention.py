import math
import unittest
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices


class TestNPUScaledDotProductAttention(TestCase):
    def get_atten_masks(self, is_causal):
        if is_causal[0] == 2:
            shape = [1, 1, 256, 256]
        else:
            shape = [128, 256]
        atten_masks = torch.from_numpy(np.triu(np.ones(shape), k=1))
        return atten_masks

    def scaled_dot_product_exec(self, query, key, value, atten_mask, is_causal):
        dropout_p = 0
        if is_causal[0] == 1:
            res = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, None, dropout_p, is_causal[1])
        elif is_causal[0] == 2 or is_causal[0] == 3:
            res = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, atten_mask, dropout_p, is_causal[1])
        return res
    
    # is_causal = [idx, is_causal]
    def check_result(self, query, key, value, is_causal):
        atten_masks = self.get_atten_masks(is_causal)
        output = self.scaled_dot_product_exec(query, key, value,
            torch.tensor(atten_masks).bool(), is_causal)
        fa_result = self.scaled_dot_product_exec(query.npu(), key.npu(), value.npu(),
            torch.tensor(atten_masks).to(torch.float16).bool().npu(), is_causal)
        self.assertRtolEqual(output, fa_result, prec=0.01, prec16=0.01)


    @SupportedDevices(['Ascend910B'])
    def test_npu_scaled_dot_product_attention(self, device="npu"):
        # is_causal: [idx, is_causal]
        is_causal_list = [
            [1, True],
            [2, False],
            [3, False]
        ]
        key = torch.randn(1, 8, 256, 256, dtype=torch.float16)
        value = torch.randn(1, 8, 256, 256, dtype=torch.float16)

        for is_causal in is_causal_list:
            if is_causal[0] <= 2:
                query = torch.randn(1, 8, 256, 256, dtype=torch.float16)
            elif is_causal[0] == 3:
                query = torch.randn(1, 8, 128, 256, dtype=torch.float16)
            self.check_result(query, key, value, is_causal)

if __name__ == "__main__":
    run_tests()
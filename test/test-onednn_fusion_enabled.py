"""
Add validation cases for torch.jit APIs on NPU:

1. Official jit test files lack sufficient validation for onednn fusion switch APIs, so supplementary verification is added.

2. This change validates torch.jit.onednn_fusion_enabled and torch.jit.enable_onednn_fusion on NPU.
"""

import torch
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestOneDNNJitAPI(TestCase):

    def test_onednn_fusion_enabled_api_exists(self):
        result = torch.jit.onednn_fusion_enabled()
        self.assertTrue(isinstance(result, bool))

    def test_onednn_fusion_enable_disable_roundtrip(self):
        original_state = torch.jit.onednn_fusion_enabled()

        torch.jit.enable_onednn_fusion(True)
        self.assertTrue(torch.jit.onednn_fusion_enabled())

        torch.jit.enable_onednn_fusion(False)
        self.assertFalse(torch.jit.onednn_fusion_enabled())

        torch.jit.enable_onednn_fusion(original_state)


if __name__ == '__main__':
    run_tests()

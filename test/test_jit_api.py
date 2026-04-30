# Owner(s): ["module: torchjit"]
"""
Add validation cases for torch.jit APIs.

1. Official jit test files lack sufficient validation for some torch.jit APIs, so this file is added.
2. This file validates:
torch.jit.onednn_fusion_enabled
(extendable)
"""

import torch
from torch.testing._internal.common_utils import run_tests, TestCase


class TestOneDNNJitAPI(TestCase):
    def test_onednn_fusion_enabled_returns_bool(self):
        result = torch.jit.onednn_fusion_enabled()
        self.assertIsInstance(result, bool)

    def test_onednn_fusion_enabled_consistent(self):
        result1 = torch.jit.onednn_fusion_enabled()
        result2 = torch.jit.onednn_fusion_enabled()
        self.assertEqual(result1, result2)


if __name__ == "__main__":
    run_tests()

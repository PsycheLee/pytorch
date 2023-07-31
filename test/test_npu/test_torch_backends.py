import contextlib
import collections

import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TorchBackendsApiTestCase(TestCase):

    def test_flash_sdp_enabled(self):
        res = torch.npu.flash_sdp_enabled()
        self.assertEqual(res, False)

    def test_enable_flash_sdp(self):
        res = torch.npu.enable_flash_sdp(True)
        self.assertEqual(res, None)

    def test_mem_efficient_sdp_enabled(self):
        res = torch.npu.mem_efficient_sdp_enabled()
        self.assertEqual(res, False)

    def test_enable_mem_efficient_sdp(self):
        res = torch.npu.enable_mem_efficient_sdp(True)
        self.assertEqual(res, None)

    def test_math_sdp_enabled(self):
        res = torch.npu.math_sdp_enabled()
        self.assertEqual(res, False)

    def test_enable_math_sdp(self):
        res = torch.npu.enable_math_sdp(True)
        self.assertEqual(res, None)

    def test_sdp_kernel(self):
        res = torch.npu.sdp_kernel()
        self.assertEqual(res, None)

    def test_aclnn_allow_hf32(self):
        torch.npu.aclnn.allow_hf32 = True
        res = torch.npu.aclnn.allow_hf32
        self.assertEqual(res, True)
        torch.npu.aclnn.allow_hf32 = False
        res = torch.npu.aclnn.allow_hf32
        self.assertEqual(res, False)

    def test_matmul_allow_hf32(self):
        torch.npu.matmul.allow_hf32 = True
        res = torch.npu.matmul.allow_hf32
        self.assertEqual(res, True)
        torch.npu.matmul.allow_hf32 = False
        res = torch.npu.matmul.allow_hf32
        self.assertEqual(res, False)

    def test_preferred_linalg_library(self):
        res = torch.npu.preferred_linalg_library()
        self.assertEqual(res, torch._C._LinalgBackend.Default)
        res = torch.npu.preferred_linalg_library("Cusolver")
        self.assertEqual(res, torch._C._LinalgBackend.Default)
        res = torch.npu.preferred_linalg_library(torch._C._LinalgBackend.Magma)
        self.assertEqual(res, torch._C._LinalgBackend.Default)


if __name__ == "__main__":
    run_tests()

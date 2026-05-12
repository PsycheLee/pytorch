"""Regressions for aten::view / aten::as_strided on QuantizedPrivateUse1 (Quantizednpu).

Quantized NPU tensors need explicit QuantizedPrivateUse1 registrations; transpose uses
as_strided, and contiguous ravel uses view after copy.
"""
import unittest

import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestQuantizedViewFlattenRavel(TestCase):
    def _qtensor(self, sizes, device):
        return torch._empty_affine_quantized(
            sizes,
            scale=2,
            zero_point=3,
            dtype=torch.quint8,
            device=device,
        )

    def test_quantized_view_flatten_ravel_aligns_with_cpu(self):
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available")

        device = "npu"
        for shape in [(5, 5, 5, 5), (0, 2, 3), (3, 0, 2)]:
            q_cpu = self._qtensor(list(shape), "cpu")
            q_npu = self._qtensor(list(shape), device)
            self.assertEqual(q_npu.device.type, "npu")
            self.assertTrue(q_npu.is_quantized())

            self.assertEqual(q_cpu.view(-1), q_npu.view(-1).cpu())

            flat = q_npu.flatten(0, -1)
            self.assertEqual(flat.shape, (q_npu.numel(),))
            self.assertEqual(q_cpu.flatten(0, -1), flat.cpu())

            if q_npu.numel() > 0:
                flat12 = q_npu.flatten(0, 2)
                self.assertEqual(q_cpu.flatten(0, 2), flat12.cpu())

            r = q_npu.ravel()
            self.assertEqual(q_cpu.ravel(), r.cpu())
            self.assertTrue(r.is_contiguous())

    def test_quantized_transpose_ravel_matches_cpu(self):
        """Mirror TestOldViewOps.test_ravel nc=True for QTensor (transpose -> as_strided)."""
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available")

        q_cpu = self._qtensor([5, 5], "cpu")
        q_npu = self._qtensor([5, 5], "npu")
        nc_cpu = q_cpu.t()
        nc_npu = q_npu.t()
        self.assertFalse(nc_npu.is_contiguous())
        flat_cpu = nc_cpu.contiguous().view(-1)
        flat_npu = nc_npu.ravel()
        self.assertEqual(flat_cpu, flat_npu.cpu())
        self.assertTrue(flat_npu.is_contiguous())


if __name__ == "__main__":
    run_tests()

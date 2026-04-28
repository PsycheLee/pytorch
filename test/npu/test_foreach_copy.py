# Owner(s): ["oncall: distributed"]

import torch_npu
from torch_npu.testing.testcase import run_tests, TestCase

import torch


class TestForeachCopy(TestCase):
    """_foreach_copy_ on NPU: fast path uses async copies; slow path forwards non_blocking."""

    def test_foreach_copy_fast_path_basic_non_blocking_true(self):
        src_tensors = [torch.randn(4, 8, device="npu"), torch.randn(4, 8, device="npu")]
        dst_tensors = [torch.empty_like(t) for t in src_tensors]
        torch._foreach_copy_(dst_tensors, src_tensors, non_blocking=True)
        torch_npu.npu.synchronize()
        self.assertEqual(dst_tensors, src_tensors)

    def test_foreach_copy_fast_path_default_non_blocking(self):
        # Schema default is non_blocking=False; fast path still schedules async copies internally.
        src_tensors = [torch.randn(4, 8, device="npu"), torch.randn(4, 8, device="npu")]
        dst_tensors = [torch.empty_like(t) for t in src_tensors]
        torch._foreach_copy_(dst_tensors, src_tensors)
        torch_npu.npu.synchronize()
        self.assertEqual(dst_tensors, src_tensors)

    def test_foreach_copy_fast_path_non_blocking_false_still_async(self):
        """Explicit False does not force blocking on fast path (aligned with CUDA fused path spirit)."""
        src_tensors = [torch.randn(4, 8, device="npu"), torch.randn(4, 8, device="npu")]
        dst_tensors = [torch.empty_like(t) for t in src_tensors]
        torch._foreach_copy_(dst_tensors, src_tensors, non_blocking=False)
        torch_npu.npu.synchronize()
        self.assertEqual(dst_tensors, src_tensors)

    def test_foreach_copy_slow_path_stride_mismatch_non_blocking_true(self):
        src0 = torch.randn(4, 6, device="npu").t()
        src1 = torch.randn(4, 6, device="npu").t()
        dst0 = torch.zeros(6, 4, device="npu")
        dst1 = torch.zeros(6, 4, device="npu")
        self.assertNotEqual(src0.stride(), dst0.stride())
        self.assertNotEqual(src1.stride(), dst1.stride())

        torch._foreach_copy_([dst0, dst1], [src0, src1], non_blocking=True)
        torch_npu.npu.synchronize()
        self.assertEqual(dst0, src0)
        self.assertEqual(dst1, src1)

    def test_foreach_copy_slow_path_stride_mismatch_non_blocking_false(self):
        """Slow path forwards non_blocking=False to each copy_."""
        src0 = torch.randn(4, 6, device="npu").t()
        src1 = torch.randn(4, 6, device="npu").t()
        dst0 = torch.zeros(6, 4, device="npu")
        dst1 = torch.zeros(6, 4, device="npu")

        torch._foreach_copy_([dst0, dst1], [src0, src1], non_blocking=False)
        self.assertEqual(dst0, src0)
        self.assertEqual(dst1, src1)

    def test_foreach_copy_slow_path_mixed_dst_dtype(self):
        src0 = torch.randn(3, 5, device="npu", dtype=torch.float32)
        src1 = torch.randn(3, 5, device="npu", dtype=torch.float32)
        dst0 = torch.empty(3, 5, device="npu", dtype=torch.float16)
        dst1 = torch.empty(3, 5, device="npu", dtype=torch.float32)

        torch._foreach_copy_([dst0, dst1], [src0, src1], non_blocking=True)
        torch_npu.npu.synchronize()
        self.assertRtolEqual(dst0.cpu().numpy(), src0.cpu().to(torch.float16).numpy())
        self.assertRtolEqual(dst1.cpu().numpy(), src1.cpu().numpy())

    def test_foreach_copy_length_mismatch_raises(self):
        src_tensors = [torch.randn(2, 3, device="npu"), torch.randn(2, 3, device="npu")]
        dst_tensors = [torch.empty(2, 3, device="npu")]
        with self.assertRaisesRegex(RuntimeError, "same number of tensors"):
            torch._foreach_copy_(dst_tensors, src_tensors)


if __name__ == "__main__":
    run_tests()

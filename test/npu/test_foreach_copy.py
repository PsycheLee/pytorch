import torch

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestForeachCopy(TestCase):
    def test_foreach_copy_fast_path_basic(self):
        src_tensors = [torch.randn(4, 8, device="npu"), torch.randn(4, 8, device="npu")]
        dst_tensors = [torch.empty_like(t) for t in src_tensors]
        torch._foreach_copy_(dst_tensors, src_tensors, non_blocking=True)
        torch_npu.npu.synchronize()
        self.assertEqual(dst_tensors, src_tensors)

    def test_foreach_copy_slow_path_stride_mismatch(self):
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

import tempfile

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestFileSystemWriterStage(TestCase):

    def test_stage_npu_to_cpu(self):
        """验证 stage 将 NPU 张量转移到 CPU"""
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        with tempfile.TemporaryDirectory() as tmp_dir:
            writer = FileSystemWriter(tmp_dir)

            npu_tensor = torch.randn(3, 4, device="npu")
            state_dict = {"weight": npu_tensor}

            staged = writer.stage(state_dict)

            self.assertEqual(staged["weight"].device.type, "cpu")
            self.assertEqual(
                staged["weight"].shape, npu_tensor.shape
            )
            self.assertTrue(
                torch.allclose(staged["weight"], npu_tensor.cpu())
            )

    def test_stage_cpu_tensor(self):
        """验证 stage 对 CPU 张量也能正常工作"""
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        with tempfile.TemporaryDirectory() as tmp_dir:
            writer = FileSystemWriter(tmp_dir)

            cpu_tensor = torch.randn(2, 5)
            state_dict = {"bias": cpu_tensor}

            staged = writer.stage(state_dict)

            self.assertEqual(staged["bias"].device.type, "cpu")
            self.assertTrue(
                torch.allclose(staged["bias"], cpu_tensor)
            )

    def test_stage_mixed_devices(self):
        """验证 stage 处理混合设备的 state_dict"""
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        with tempfile.TemporaryDirectory() as tmp_dir:
            writer = FileSystemWriter(tmp_dir)

            state_dict = {
                "npu_param": torch.randn(3, 3, device="npu"),
                "cpu_param": torch.randn(2, 2),
            }

            staged = writer.stage(state_dict)

            self.assertEqual(staged["npu_param"].device.type, "cpu")
            self.assertEqual(staged["cpu_param"].device.type, "cpu")


if __name__ == "__main__":
    run_tests()

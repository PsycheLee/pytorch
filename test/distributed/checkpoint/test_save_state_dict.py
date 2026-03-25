import os
import tempfile

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestSaveStateDict(TestCase):

    def test_save_state_dict_basic(self):
        """验证 save_state_dict 能正确保存 state_dict"""
        from torch.distributed.checkpoint.state_dict_saver import save_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dict = {
                "weight": torch.randn(3, 4),
                "bias": torch.randn(4),
            }

            metadata = save_state_dict(
                state_dict,
                FileSystemWriter(tmp_dir),
                no_dist=True,
            )

            self.assertIsNotNone(metadata)
            # 验证文件已写入
            self.assertTrue(len(os.listdir(tmp_dir)) > 0)

    def test_save_state_dict_npu_tensors(self):
        """验证 save_state_dict 能保存 NPU 张量"""
        from torch.distributed.checkpoint.state_dict_saver import save_state_dict
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict
        from torch.distributed.checkpoint.filesystem import (
            FileSystemWriter,
            FileSystemReader,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            original = {
                "weight": torch.randn(3, 4, device="npu"),
                "bias": torch.randn(4, device="npu"),
            }

            save_state_dict(
                original,
                FileSystemWriter(tmp_dir),
                no_dist=True,
            )

            # 加载并验证
            loaded = {
                "weight": torch.zeros(3, 4),
                "bias": torch.zeros(4),
            }
            load_state_dict(
                loaded,
                FileSystemReader(tmp_dir),
                no_dist=True,
            )

            self.assertTrue(
                torch.allclose(loaded["weight"], original["weight"].cpu())
            )
            self.assertTrue(
                torch.allclose(loaded["bias"], original["bias"].cpu())
            )

    def test_save_state_dict_returns_metadata(self):
        """验证 save_state_dict 返回 Metadata 对象"""
        from torch.distributed.checkpoint.state_dict_saver import save_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemWriter
        from torch.distributed.checkpoint.metadata import Metadata

        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dict = {"param": torch.randn(2, 2)}

            metadata = save_state_dict(
                state_dict,
                FileSystemWriter(tmp_dir),
                no_dist=True,
            )

            self.assertIsInstance(metadata, Metadata)
            self.assertIn("param", metadata.state_dict_metadata)


if __name__ == "__main__":
    run_tests()

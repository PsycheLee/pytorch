import tempfile

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestLoadStateDict(TestCase):

    def _save_checkpoint(self, state_dict, path):
        """辅助方法：保存 checkpoint"""
        from torch.distributed.checkpoint.state_dict_saver import save_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        save_state_dict(state_dict, FileSystemWriter(path), no_dist=True)

    def test_load_state_dict_basic(self):
        """验证 load_state_dict 能正确加载 checkpoint"""
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            original = {
                "weight": torch.randn(3, 4),
                "bias": torch.randn(4),
            }
            self._save_checkpoint(original, tmp_dir)

            loaded = {
                "weight": torch.zeros(3, 4),
                "bias": torch.zeros(4),
            }
            load_state_dict(
                loaded,
                FileSystemReader(tmp_dir),
                no_dist=True,
            )

            self.assertTrue(torch.allclose(loaded["weight"], original["weight"]))
            self.assertTrue(torch.allclose(loaded["bias"], original["bias"]))

    def test_load_state_dict_to_npu(self):
        """验证 load_state_dict 能将数据加载到 NPU 张量"""
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            original = {
                "weight": torch.randn(3, 4),
            }
            self._save_checkpoint(original, tmp_dir)

            # 创建 NPU 目标张量
            loaded = {
                "weight": torch.zeros(3, 4, device="npu"),
            }
            load_state_dict(
                loaded,
                FileSystemReader(tmp_dir),
                no_dist=True,
            )

            self.assertEqual(loaded["weight"].device.type, "npu")
            self.assertTrue(
                torch.allclose(loaded["weight"].cpu(), original["weight"])
            )

    def test_load_state_dict_preserves_shape(self):
        """验证 load_state_dict 保持张量形状不变"""
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            original = {
                "param": torch.randn(5, 6, 7),
            }
            self._save_checkpoint(original, tmp_dir)

            loaded = {
                "param": torch.zeros(5, 6, 7),
            }
            load_state_dict(
                loaded,
                FileSystemReader(tmp_dir),
                no_dist=True,
            )

            self.assertEqual(loaded["param"].shape, torch.Size([5, 6, 7]))
            self.assertTrue(torch.allclose(loaded["param"], original["param"]))


if __name__ == "__main__":
    run_tests()

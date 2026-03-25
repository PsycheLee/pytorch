import tempfile
import os

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestTorchSaveToDcp(TestCase):

    def test_torch_save_to_dcp_basic(self):
        """验证 torch_save_to_dcp 将 torch.save 文件转换为 DCP 格式"""
        from torch.distributed.checkpoint.format_utils import torch_save_to_dcp
        from torch.distributed.checkpoint.filesystem import FileSystemReader
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict

        with tempfile.TemporaryDirectory() as tmp_dir:
            torch_path = os.path.join(tmp_dir, "model.pt")
            dcp_dir = os.path.join(tmp_dir, "dcp_checkpoint")

            # 创建并保存 state_dict
            original = {
                "weight": torch.randn(3, 4),
                "bias": torch.randn(4),
            }
            torch.save(original, torch_path)

            # 转换为 DCP 格式
            torch_save_to_dcp(torch_path, dcp_dir)

            # 验证 DCP 目录已创建
            self.assertTrue(os.path.isdir(dcp_dir))

            # 加载 DCP 并验证数据
            loaded = {
                "weight": torch.zeros(3, 4),
                "bias": torch.zeros(4),
            }
            load_state_dict(loaded, FileSystemReader(dcp_dir), no_dist=True)

            self.assertTrue(torch.allclose(loaded["weight"], original["weight"]))
            self.assertTrue(torch.allclose(loaded["bias"], original["bias"]))

    def test_torch_save_to_dcp_creates_metadata(self):
        """验证转换后生成了 DCP metadata 文件"""
        from torch.distributed.checkpoint.format_utils import torch_save_to_dcp

        with tempfile.TemporaryDirectory() as tmp_dir:
            torch_path = os.path.join(tmp_dir, "model.pt")
            dcp_dir = os.path.join(tmp_dir, "dcp_out")

            state_dict = {"param": torch.randn(2, 2)}
            torch.save(state_dict, torch_path)

            torch_save_to_dcp(torch_path, dcp_dir)

            # DCP 格式应包含 .metadata 文件
            metadata_path = os.path.join(dcp_dir, ".metadata")
            self.assertTrue(os.path.exists(metadata_path))


if __name__ == "__main__":
    run_tests()

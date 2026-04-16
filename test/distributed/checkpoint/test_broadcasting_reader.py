"""
Add validation cases for BroadcastingTorchSaveReader APIs:
1. pytorch/test/distributed/checkpoint/test_format_utils.py from PyTorch community lacks sufficient API validations, so this file is added.
2. This file validates following api:
torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.reset
torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.set_up_storage_reader
torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.validate_checkpoint_id
 (extendable)
"""

import os
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch_npu
from torch.distributed.checkpoint.format_utils import BroadcastingTorchSaveReader

from torch.testing._internal.common_utils import TestCase, run_tests


class TestBroadcastingTorchSaveReader(TestCase):
    """针对 BroadcastingTorchSaveReader 纯逻辑 API 的独立单元测试

    本测试通过 mock 分布式函数，无需启动进程组即可完整验证所有 API。
    """

    def setUp(self):
        """每个测试方法运行前都会执行：创建一个有效的临时 checkpoint 文件"""
        self.temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
        torch.save({"dummy": torch.tensor([1, 2, 3])}, self.temp_file.name)
        self.temp_file.close()
        self.valid_checkpoint_id = self.temp_file.name

    def tearDown(self):
        """每个测试方法运行后都会执行：删除临时文件，清理环境"""
        if os.path.exists(self.valid_checkpoint_id):
            os.unlink(self.valid_checkpoint_id)

    def test_validate_checkpoint_id_valid_path(self):
        """传入真实存在的文件路径，应返回 True"""
        result = BroadcastingTorchSaveReader.validate_checkpoint_id(self.valid_checkpoint_id)
        self.assertTrue(result, "valid checkpoint file should return True")

    def test_validate_checkpoint_id_invalid_path(self):
        """传入不存在的文件路径，应返回 False"""
        non_existent = "/tmp/does_not_exist_12345.pt"
        result = BroadcastingTorchSaveReader.validate_checkpoint_id(non_existent)
        self.assertFalse(result, "non-existent file should return False")

    def test_reset_updates_checkpoint_id(self):
        """验证 reset 方法能正确更新内部的 checkpoint_id"""
        reader = BroadcastingTorchSaveReader(checkpoint_id="/old/path.pt")
        new_path = "/new/path.pt"
        reader.reset(new_path)
        self.assertEqual(reader.checkpoint_id, new_path, "reset should update checkpoint_id")

    def test_reset_none(self):
        reader = BroadcastingTorchSaveReader(checkpoint_id="abc")
        reader.reset(None)
        self.assertIsNone(reader.checkpoint_id)

    class DummyMetadata:
        pass

    @patch("torch.distributed.get_rank")
    def test_set_up_storage_reader_sets_coordinator_flag(self, mock_get_rank):
        mock_get_rank.return_value = 0

        reader = BroadcastingTorchSaveReader(checkpoint_id=self.valid_checkpoint_id)
        metadata = self.DummyMetadata()

        reader.set_up_storage_reader(metadata, is_coordinator=True)
        self.assertTrue(reader.is_coordinator, "is_coordinator should be set to True")

        reader.set_up_storage_reader(metadata, is_coordinator=False)
        self.assertFalse(reader.is_coordinator, "is_coordinator should be set to False")

    @patch("torch.distributed.get_rank")
    def test_set_up_storage_reader_coordinator_rank_mismatch_raises(self, mock_get_rank):
        mock_get_rank.return_value = 1

        reader = BroadcastingTorchSaveReader(checkpoint_id=self.valid_checkpoint_id, coordinator_rank=0)
        metadata = self.DummyMetadata()

        with self.assertRaises(AssertionError, msg="Should raise AssertionError when coordinator rank mismatches"):
            reader.set_up_storage_reader(metadata, is_coordinator=True)

    def test_set_up_storage_reader_requires_checkpoint_id(self):
        reader = BroadcastingTorchSaveReader(checkpoint_id=None)
        metadata = self.DummyMetadata()

        with patch("torch.distributed.get_rank", return_value=0):
            with self.assertRaises(AssertionError, msg="checkpoint_id not set should raise AssertionError"):
                reader.set_up_storage_reader(metadata, is_coordinator=True)


if __name__ == "__main__":
    run_tests()
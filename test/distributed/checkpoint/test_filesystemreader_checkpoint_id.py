import os
import tempfile

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestFileSystemReaderCheckpointId(TestCase):

    def test_checkpoint_id_returns_path(self):
        """验证 checkpoint_id 属性返回正确的路径"""
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            reader = FileSystemReader(tmp_dir)
            self.assertEqual(str(reader.checkpoint_id), tmp_dir)

    def test_checkpoint_id_string_path(self):
        """验证 checkpoint_id 对字符串路径正确返回"""
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            path_str = str(tmp_dir)
            reader = FileSystemReader(path_str)
            self.assertEqual(str(reader.checkpoint_id), path_str)

    def test_checkpoint_id_type(self):
        """验证 checkpoint_id 返回类型为 str 或 os.PathLike"""
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            reader = FileSystemReader(tmp_dir)
            checkpoint_id = reader.checkpoint_id
            self.assertTrue(
                isinstance(checkpoint_id, (str, os.PathLike))
            )


if __name__ == "__main__":
    run_tests()

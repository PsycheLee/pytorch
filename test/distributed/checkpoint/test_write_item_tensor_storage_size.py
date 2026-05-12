"""
Add validation cases for torch.distributed.checkpoint.planner.WriteItem.tensor_storage_size on NPU.

This file validates:
1. Tensor and shard write items return the correct storage size in bytes.
2. Non-tensor write item returns None.
"""

import torch
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
)
from torch.distributed.checkpoint.planner import (
    TensorWriteData,
    WriteItem,
    WriteItemType,
)
from torch.testing._internal.common_utils import TestCase, run_tests


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


class TestWriteItemTensorStorageSize(TestCase):

    def _make_tensor_write_item(self, tensor, write_item_type):
        tensor_data = TensorWriteData(
            chunk=ChunkStorageMetadata(
                offsets=torch.Size([0] * tensor.dim()),
                sizes=tensor.size(),
            ),
            properties=TensorProperties.create_from_tensor(tensor),
            size=tensor.size(),
        )

        return WriteItem(
            index=MetadataIndex("tensor"),
            type=write_item_type,
            tensor_data=tensor_data,
        )

    def test_tensor_storage_size_returns_tensor_nbytes(self):
        for dtype in (torch.float32, torch.float16, torch.int8):
            tensor = torch.empty((2, 3), dtype=dtype).to(device_type)
            write_item = self._make_tensor_write_item(
                tensor,
                WriteItemType.TENSOR,
            )

            expected_size = tensor.numel() * tensor.element_size()
            self.assertEqual(write_item.tensor_storage_size(), expected_size)

    def test_tensor_storage_size_returns_shard_nbytes(self):
        tensor = torch.empty((2, 3), dtype=torch.float32).to(device_type)
        write_item = self._make_tensor_write_item(
            tensor,
            WriteItemType.SHARD,
        )

        expected_size = tensor.numel() * tensor.element_size()
        self.assertEqual(write_item.tensor_storage_size(), expected_size)

    def test_tensor_storage_size_returns_none_for_non_tensor_write(self):
        write_item = WriteItem(
            index=MetadataIndex("bytes"),
            type=WriteItemType.BYTE_IO,
        )

        self.assertIsNone(write_item.tensor_storage_size())


if __name__ == "__main__":
    run_tests()

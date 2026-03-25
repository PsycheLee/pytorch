import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestDefaultLoadPlannerTransformTensor(TestCase):

    def test_transform_tensor_identity(self):
        """验证默认 transform_tensor 返回原始张量（恒等变换）"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.planner import ReadItem, LoadItemType
        from torch.distributed.checkpoint.metadata import (
            MetadataIndex,
            TensorStorageMetadata,
            TensorProperties,
            ChunkStorageMetadata,
        )

        tensor = torch.randn(3, 4, device="npu")
        state_dict = {"weight": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        # 构造一个 ReadItem
        dest_index = MetadataIndex("weight")
        dest_offsets = torch.Size([0, 0])
        storage_index = MetadataIndex("weight")
        storage_offsets = torch.Size([0, 0])
        lengths = torch.Size([3, 4])

        read_item = ReadItem(
            type=LoadItemType.TENSOR,
            dest_index=dest_index,
            dest_offsets=dest_offsets,
            storage_index=storage_index,
            storage_offsets=storage_offsets,
            lengths=lengths,
        )

        result = planner.transform_tensor(read_item, tensor)
        self.assertIs(result, tensor)

    def test_transform_tensor_preserves_device(self):
        """验证 transform_tensor 不改变张量设备"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.planner import ReadItem, LoadItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(2, 5, device="npu")
        state_dict = {"param": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        dest_index = MetadataIndex("param")
        read_item = ReadItem(
            type=LoadItemType.TENSOR,
            dest_index=dest_index,
            dest_offsets=torch.Size([0, 0]),
            storage_index=dest_index,
            storage_offsets=torch.Size([0, 0]),
            lengths=torch.Size([2, 5]),
        )

        result = planner.transform_tensor(read_item, tensor)
        self.assertEqual(result.device.type, "npu")
        self.assertEqual(result.shape, torch.Size([2, 5]))

    def test_transform_tensor_cpu(self):
        """验证 CPU 张量的 transform_tensor"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.planner import ReadItem, LoadItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(4, 4)
        state_dict = {"bias": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        dest_index = MetadataIndex("bias")
        read_item = ReadItem(
            type=LoadItemType.TENSOR,
            dest_index=dest_index,
            dest_offsets=torch.Size([0, 0]),
            storage_index=dest_index,
            storage_offsets=torch.Size([0, 0]),
            lengths=torch.Size([4, 4]),
        )

        result = planner.transform_tensor(read_item, tensor)
        self.assertIs(result, tensor)


if __name__ == "__main__":
    run_tests()

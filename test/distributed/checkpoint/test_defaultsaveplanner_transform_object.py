import io

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestDefaultSavePlannerTransformObject(TestCase):

    def test_transform_object_tensor(self):
        """验证 transform_object 对张量直接返回（恒等变换）"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.planner import WriteItem, WriteItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(3, 4, device="npu")
        state_dict = {"weight": tensor}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        write_item = WriteItem(
            index=MetadataIndex("weight"),
            type=WriteItemType.TENSOR,
        )

        result = planner.transform_object(write_item, tensor)
        self.assertIs(result, tensor)

    def test_transform_object_byte_io(self):
        """验证 transform_object 对 BYTE_IO 类型序列化为 BytesIO"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.planner import WriteItem, WriteItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        obj = {"lr": 0.01, "momentum": 0.9}
        state_dict = {"config": obj}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        write_item = WriteItem(
            index=MetadataIndex("config"),
            type=WriteItemType.BYTE_IO,
        )

        result = planner.transform_object(write_item, obj)
        self.assertIsInstance(result, io.BytesIO)

        # 验证序列化数据可以被反序列化
        result.seek(0)
        loaded = torch.load(result, weights_only=False)
        self.assertEqual(loaded["lr"], 0.01)
        self.assertEqual(loaded["momentum"], 0.9)

    def test_transform_object_shard(self):
        """验证 transform_object 对 SHARD 类型直接返回"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.planner import WriteItem, WriteItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(4, 4, device="npu")
        state_dict = {"shard": tensor}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        write_item = WriteItem(
            index=MetadataIndex("shard"),
            type=WriteItemType.SHARD,
        )

        result = planner.transform_object(write_item, tensor)
        self.assertIs(result, tensor)


if __name__ == "__main__":
    run_tests()

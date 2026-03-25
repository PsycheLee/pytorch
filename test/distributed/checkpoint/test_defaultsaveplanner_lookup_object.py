import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestDefaultSavePlannerLookupObject(TestCase):

    def test_lookup_object_tensor(self):
        """验证 lookup_object 能正确查找 NPU 张量"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor_a = torch.randn(3, 4, device="npu")
        tensor_b = torch.randn(5, device="npu")
        state_dict = {"weight": tensor_a, "bias": tensor_b}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        index_a = MetadataIndex("weight")
        result_a = planner.lookup_object(index_a)
        self.assertIs(result_a, tensor_a)

        index_b = MetadataIndex("bias")
        result_b = planner.lookup_object(index_b)
        self.assertIs(result_b, tensor_b)

    def test_lookup_object_non_tensor(self):
        """验证 lookup_object 能查找非张量对象"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        obj = {"lr": 0.01, "epochs": 10}
        state_dict = {"optimizer_config": obj}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        index = MetadataIndex("optimizer_config")
        result = planner.lookup_object(index)
        self.assertIs(result, obj)

    def test_lookup_object_nested(self):
        """验证 lookup_object 查找嵌套 state_dict 中的张量"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(2, 3, device="npu")
        state_dict = {"layer.weight": tensor}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        index = MetadataIndex("layer.weight")
        result = planner.lookup_object(index)
        self.assertIs(result, tensor)


if __name__ == "__main__":
    run_tests()

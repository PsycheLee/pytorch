import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestDefaultLoadPlannerLookupTensor(TestCase):

    def test_lookup_tensor_basic(self):
        """验证 lookup_tensor 能正确从 state_dict 中查找张量"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor_a = torch.randn(3, 4, device="npu")
        tensor_b = torch.randn(5, 6, device="npu")
        state_dict = {"weight": tensor_a, "bias": tensor_b}

        planner = DefaultLoadPlanner()
        # set_up_planner 需要 state_dict, metadata, is_coordinator 参数
        # metadata 可以为 None（lookup_tensor 不依赖 metadata）
        planner.state_dict = state_dict

        index_a = MetadataIndex("weight")
        result_a = planner.lookup_tensor(index_a)
        self.assertIs(result_a, tensor_a)

        index_b = MetadataIndex("bias")
        result_b = planner.lookup_tensor(index_b)
        self.assertIs(result_b, tensor_b)

    def test_lookup_tensor_with_offset(self):
        """验证带 offset 的 MetadataIndex 查找"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(4, 4, device="npu")
        state_dict = {"param": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        index = MetadataIndex("param", [0, 0])
        result = planner.lookup_tensor(index)
        self.assertEqual(result.shape, tensor.shape)

    def test_lookup_tensor_cpu(self):
        """验证 CPU 张量的 lookup_tensor"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(2, 3)
        state_dict = {"layer.weight": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        index = MetadataIndex("layer.weight")
        result = planner.lookup_tensor(index)
        self.assertIs(result, tensor)


if __name__ == "__main__":
    run_tests()

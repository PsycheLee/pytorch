import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestDynamicMetaLoadPlannerSetUpPlanner(TestCase):

    def test_set_up_planner_builds_metadata(self):
        """验证 set_up_planner 从 state_dict 动态构建 metadata"""
        from torch.distributed.checkpoint.format_utils import (
            DynamicMetaLoadPlanner,
        )

        state_dict = {
            "weight": torch.randn(3, 4, device="npu"),
            "bias": torch.randn(4, device="npu"),
        }

        planner = DynamicMetaLoadPlanner()
        planner.set_up_planner(state_dict, metadata=None, is_coordinator=True)

        self.assertIsNotNone(planner.metadata)
        self.assertIn("weight", planner.metadata.state_dict_metadata)
        self.assertIn("bias", planner.metadata.state_dict_metadata)

    def test_set_up_planner_metadata_shape(self):
        """验证动态构建的 metadata 包含正确的形状信息"""
        from torch.distributed.checkpoint.format_utils import (
            DynamicMetaLoadPlanner,
        )

        state_dict = {
            "param": torch.randn(5, 6, device="npu"),
        }

        planner = DynamicMetaLoadPlanner()
        planner.set_up_planner(state_dict, metadata=None, is_coordinator=True)

        meta = planner.metadata.state_dict_metadata["param"]
        self.assertEqual(meta.size, torch.Size([5, 6]))

    def test_set_up_planner_cpu_tensors(self):
        """验证 set_up_planner 对 CPU 张量也能正常工作"""
        from torch.distributed.checkpoint.format_utils import (
            DynamicMetaLoadPlanner,
        )

        state_dict = {
            "layer.weight": torch.randn(4, 4),
            "layer.bias": torch.randn(4),
        }

        planner = DynamicMetaLoadPlanner()
        planner.set_up_planner(state_dict, metadata=None, is_coordinator=True)

        self.assertIn("layer.weight", planner.metadata.state_dict_metadata)
        self.assertIn("layer.bias", planner.metadata.state_dict_metadata)


if __name__ == "__main__":
    run_tests()

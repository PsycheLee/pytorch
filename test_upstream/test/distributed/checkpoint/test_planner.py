# Owner(s): ["oncall: distributed"]

import sys
import torch
# ---------------------------------------------------------
# 对齐规范要求：导入 torch_npu 并设置 TEST_CUDA = False
# ---------------------------------------------------------
try:
    import torch_npu
    from torch_npu.testing.test_case import TestCase, run_tests
    TEST_CUDA = False
except ImportError:
    from torch.testing._internal.common_utils import TestCase, run_tests
    TEST_CUDA = True

import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed._shard.sharded_tensor import (
    Shard,
    ShardedTensor,
    ShardedTensorMetadata,
    ShardMetadata,
)
from torch.distributed._shard.sharded_tensor.metadata import (
    TensorProperties as TensorProperties_Shard,
)
from torch.distributed.checkpoint._dedup_save_plans import dedup_save_plans
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.default_planner import (
    _create_default_local_metadata,
    create_default_global_save_plan,
    create_default_local_load_plan,
    create_default_local_save_plan,
    DefaultLoadPlanner,
    DefaultSavePlanner,
)
from torch.distributed.checkpoint.filesystem import CURRENT_DCP_VERSION
from torch.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import (
    LoadItemType,
    SavePlan,
    SavePlanner,
    WriteItemType,
)
from torch.distributed.checkpoint.planner_helpers import (
    _compare_save_plans,
    _merge_delta_local_plans,
    create_read_items_for_chunk_list,
)
from torch.testing._internal.common_utils import (
    TEST_WITH_DEV_DBG_ASAN,
)
from torch.testing._internal.distributed.checkpoint_utils import with_temp_dir
from torch.testing._internal.distributed.distributed_utils import (
    with_dist,
    with_fake_comms,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


def create_sharded_tensor(rank, world_size, shards_per_rank, shard_size=8, device="npu"):
    shards_metadata = []
    local_shards = []
    for idx in range(0, world_size * shards_per_rank):
        shard_rank = idx // shards_per_rank
        shard_md = ShardMetadata(
            shard_offsets=[idx * shard_size],
            shard_sizes=[shard_size],
            placement=f"rank:{shard_rank}/{device}:0" if device == "npu" else f"rank:{shard_rank}/cpu",
        )
        shards_metadata.append(shard_md)
        if shard_rank == rank:
            t = torch.rand(*shard_md.shard_sizes)
            if device == "npu":
                t = t.npu()
            shard = Shard.from_tensor_and_offsets(
                t,
                shard_offsets=shard_md.shard_offsets,
                rank=rank,
            )
            local_shards.append(shard)

    sharded_tensor_md = ShardedTensorMetadata(
        shards_metadata=shards_metadata,
        size=torch.Size([shard_size * len(shards_metadata)]),
        tensor_properties=TensorProperties_Shard.create_from_tensor(
            torch.zeros(1).npu() if device == "npu" else torch.zeros(1)
        ),
    )

    return ShardedTensor._init_from_local_shards_and_global_metadata(
        local_shards=local_shards, sharded_tensor_metadata=sharded_tensor_md
    )


class TestSavePlan(TestCase):
    @with_fake_comms(rank=1, world_size=4)
    def test_local_plan(self):
        device = "npu"
        tensor = torch.rand(10).npu()
        val = [1, 2, 3]
        st = create_sharded_tensor(rank=1, world_size=4, shards_per_rank=1, device=device)
        state_dict = {"tensor": tensor, "value": val, "st": st}
        plan = create_default_local_save_plan(state_dict, False)
        self.assertEqual(3, len(plan.items))
        
        wi = next(item for item in plan.items if item.index.fqn == "tensor")
        self.assertEqual(wi.index, MetadataIndex("tensor", [0]))
        self.assertEqual(wi.type, WriteItemType.TENSOR)
        self.assertEqual(wi.tensor_data.size, tensor.size())
        
        st_wi = next(item for item in plan.items if item.index.fqn == "st")
        self.assertEqual(st_wi.index, MetadataIndex("st", [8]))
        self.assertEqual(st_wi.type, WriteItemType.SHARD)
        self.assertEqual(st_wi.tensor_data.size, st.size())

    @with_fake_comms(rank=1, world_size=4)
    def test_local_plan_with_caching(self):
        device = "npu"
        tensor = torch.rand(10).npu()
        val = [1, 2, 3]
        st = create_sharded_tensor(rank=1, world_size=4, shards_per_rank=1, device=device)
        state_dict = {"tensor": tensor, "value": val, "st": st}
        planner = DefaultSavePlanner(enable_plan_caching=True)
        planner.set_up_planner(state_dict, is_coordinator=False)
        first_plan = planner.create_local_plan()

        cached_plan = SavePlanner._cached_save_plan[planner._cached_plans_key]
        self.assertEqual(first_plan, cached_plan)

        second_plan = planner.create_local_plan()
        self.assertFalse(second_plan.usable)

    def test_global_plan(self):
        device = "npu"
        def create_data(rank):
            with with_dist(rank=rank, world_size=4):
                tensor = torch.rand(10).npu()
                val = [1, 2, 3]
                st = create_sharded_tensor(rank=rank, world_size=4, shards_per_rank=1, device=device)
                state_dict = {"tensor": tensor, "value": val, "st": st}
                return create_default_local_save_plan(state_dict, rank == 0)

        all_plans = [create_data(0), create_data(1), create_data(2), create_data(3)]
        all_plans = dedup_save_plans(all_plans)
        final_plans, metadata = create_default_global_save_plan(all_plans=all_plans)

        for new_plan, old_plan in zip(final_plans, all_plans):
            for new_item, old_item in zip(new_plan.items, old_plan.items):
                self.assertEqual(new_item.index, old_item.index)
                self.assertEqual(new_item.type, old_item.type)
                self.assertEqual(new_item.tensor_data, old_item.tensor_data)

    @with_temp_dir
    def test_planner_version(self):
        device = "npu"
        original_module = nn.Linear(2, 2).npu()
        dcp.save(state_dict={"module": original_module}, checkpoint_id=self.temp_dir)

        new_module = nn.Linear(2, 2).npu()
        planner = DefaultLoadPlanner()
        dcp.load(
            state_dict={"module": new_module},
            checkpoint_id=self.temp_dir,
            planner=planner,
        )
        self.assertEqual(planner.metadata.version, CURRENT_DCP_VERSION)

if __name__ == "__main__":
    run_tests()

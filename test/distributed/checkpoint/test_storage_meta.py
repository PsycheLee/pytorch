# Copyright 2026 Ascend. All rights reserved.
"""
Add validation cases for torch.distributed.checkpoint.StorageWriter.storage_meta on NPU:
1. PyTorch community lacks direct API-level validation cases for
   torch.distributed.checkpoint.StorageWriter.storage_meta, so this file is added.
2. This file validates the base-class default contract, FileSystemWriter subclass override,
   StorageMeta fields (checkpoint_id, save_id, modules), reset() lifecycle, SavePlanner
   integration, and distributed multi-NPU consistency.
"""

import contextlib
import os
import shutil
import tempfile
import uuid
from typing import List, Optional, Union

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn
from torch.distributed.checkpoint import FileSystemWriter
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.metadata import Metadata, StorageMeta
from torch.distributed.checkpoint.storage import StorageWriter, WriteResult
from torch.futures import Future
from torch.testing._internal.distributed._shard.sharded_tensor import (
    ShardedTensorTestBase,
)

import torch_npu
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU, with_comms
from torch_npu.testing.testcase import TestCase, run_tests


class _MinimalStorageWriter(StorageWriter):
    # Subclass that implements only @abstractmethod, leaving storage_meta() to base.

    def reset(self, checkpoint_id: Union[str, os.PathLike, None] = None) -> None:
        return None

    def set_up_storage_writer(self, is_coordinator: bool) -> None:
        return None

    def prepare_local_plan(self, plan):
        return plan

    def prepare_global_plan(self, plans):
        return plans

    def write_data(self, plan, planner) -> Future[List[WriteResult]]:
        fut: Future[List[WriteResult]] = Future()
        fut.set_result([])
        return fut

    def finish(self, metadata: Metadata, results: List[List[WriteResult]]) -> None:
        return None

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Union[str, os.PathLike]) -> bool:
        return True


class TestStorageWriterBase(TestCase):
    # Base-class default behavior: storage_meta is an optional hook that returns None.

    def test_storage_meta_method_is_callable_on_base(self):
        self.assertTrue(callable(StorageWriter.storage_meta))

    def test_storage_meta_default_returns_none(self):
        writer = _MinimalStorageWriter()
        self.assertIsNone(writer.storage_meta())


class TestFileSystemWriterStorageMeta(TestCase):
    # FileSystemWriter overrides storage_meta and exposes StorageMeta fields directly.

    def test_storage_meta_is_storage_meta_instance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            self.assertIsInstance(writer.storage_meta(), StorageMeta)

    def test_storage_meta_checkpoint_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            self.assertEqual(str(writer.storage_meta().checkpoint_id), temp_dir)

    def test_storage_meta_save_id_is_uuid(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            uuid.UUID(writer.storage_meta().save_id)

    def test_storage_meta_modules_default_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            modules = writer.storage_meta().modules
            self.assertIsInstance(modules, list)
            self.assertEqual(modules, [])

    def test_storage_meta_after_reset(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                tempfile.TemporaryDirectory() as new_dir:
            writer = FileSystemWriter(temp_dir)
            meta1_save_id = writer.storage_meta().save_id

            writer.reset(checkpoint_id=new_dir)
            meta2 = writer.storage_meta()

            self.assertEqual(str(meta2.checkpoint_id), new_dir)
            self.assertNotEqual(meta1_save_id, meta2.save_id)


class TestStorageMetaSaveIntegration(TestCase):
    # dcp.save with NPU tensors completes and writer.storage_meta() stays valid.
    # We do not rely on Metadata.storage_meta from dcp.save's return value because
    # PyTorch 2.9+ leaves it None on the no_dist=True path (community Issue #177887);
    # the writer-side API contract is what StorageWriter.storage_meta defines.

    def _assert_writer_meta_valid(self, writer: FileSystemWriter,
                                  expected_dir: str) -> None:
        meta = writer.storage_meta()
        self.assertIsInstance(meta, StorageMeta)
        self.assertEqual(str(meta.checkpoint_id), expected_dir)
        uuid.UUID(meta.save_id)

    def test_storage_meta_after_save(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_dict = {"weight": torch.randn(4, 4).npu()}
            writer = FileSystemWriter(temp_dir)
            dcp.save(state_dict, storage_writer=writer, no_dist=True)

            self._assert_writer_meta_valid(writer, temp_dir)

    def test_storage_meta_with_multiple_dtypes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_dict = {
                "fp32": torch.randn(2, 2, dtype=torch.float32).npu(),
                "fp64": torch.randn(2, 2, dtype=torch.float64).npu(),
                "i32": torch.randint(0, 10, (2, 2), dtype=torch.int32).npu(),
                "i64": torch.randint(0, 10, (2, 2), dtype=torch.int64).npu(),
            }
            writer = FileSystemWriter(temp_dir)
            dcp.save(state_dict, storage_writer=writer, no_dist=True)

            self._assert_writer_meta_valid(writer, temp_dir)

    def test_storage_meta_with_nested_state_dict(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_dict = {
                "model": {
                    "layer1": {"weight": torch.randn(8, 8).npu(),
                               "bias": torch.randn(8).npu()},
                    "layer2": {"weight": torch.randn(4, 8).npu(),
                               "bias": torch.randn(4).npu()},
                },
                "optimizer": {"state": torch.randn(8).npu()},
            }
            writer = FileSystemWriter(temp_dir)
            dcp.save(state_dict, storage_writer=writer, no_dist=True)

            self._assert_writer_meta_valid(writer, temp_dir)

    def test_storage_meta_after_save_with_reset(self):
        # save -> reset -> save: writer.storage_meta() reflects the new save_id.
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            dcp.save({"w": torch.randn(4, 4).npu()},
                     storage_writer=writer, no_dist=True)
            save_id_1 = writer.storage_meta().save_id

            writer.reset(checkpoint_id=temp_dir)
            dcp.save({"w": torch.randn(4, 4).npu()},
                     storage_writer=writer, no_dist=True)
            save_id_2 = writer.storage_meta().save_id

            self.assertNotEqual(save_id_1, save_id_2)


class TestStorageMetaPlanner(TestCase):
    # SavePlanner.set_up_planner receives the storage_meta returned by the writer.

    def test_storage_meta_passed_to_planner(self):
        captured = {}

        class _CapturingPlanner(DefaultSavePlanner):
            def set_up_planner(self, state_dict, storage_meta=None,
                               is_coordinator=False):
                captured["meta"] = storage_meta
                super().set_up_planner(state_dict, storage_meta, is_coordinator)

        with tempfile.TemporaryDirectory() as temp_dir:
            state_dict = {"w": torch.randn(4, 4).npu()}
            writer = FileSystemWriter(temp_dir)
            expected = writer.storage_meta()

            dcp.save(
                state_dict,
                storage_writer=writer,
                planner=_CapturingPlanner(),
                no_dist=True,
            )

            self.assertIsInstance(captured.get("meta"), StorageMeta)
            self.assertEqual(
                str(captured["meta"].checkpoint_id),
                str(expected.checkpoint_id),
            )
            self.assertEqual(captured["meta"].save_id, expected.save_id)


class TestStorageMetaDistributed(ShardedTensorTestBase):
    # Multi-NPU contract: checkpoint_id is consistent across ranks; save_id is unique
    # to each writer instance. Tests use writer.storage_meta() to be robust against
    # the Metadata.storage_meta=None regression in PyTorch 2.9+ (Issue #177887).

    def destroy_pg(self) -> None:
        dist.barrier()
        dist.destroy_process_group()

    @property
    def world_size(self) -> int:
        return 2

    @contextlib.contextmanager
    def _shared_temp_dir(self):
        # A distributed checkpoint must live in a single directory shared by
        # all ranks. tempfile.TemporaryDirectory() is per-process and would
        # produce a different path on each rank, so rank 0 creates the
        # directory and broadcasts its path to the other ranks. This mirrors
        # the upstream torch.testing._internal.distributed.checkpoint_utils
        # .with_temp_dir helper.
        if dist.get_rank() == 0:
            temp_dir = tempfile.mkdtemp()
        else:
            temp_dir = ""
        object_list = [temp_dir]
        dist.broadcast_object_list(object_list, src=0)
        temp_dir = object_list[0]
        try:
            yield temp_dir
        finally:
            dist.barrier()
            if dist.get_rank() == 0:
                shutil.rmtree(temp_dir, ignore_errors=True)

    @with_comms
    @skipIfUnsupportMultiNPU(2)
    def test_storage_meta_checkpoint_id_consistency_across_ranks(self) -> None:
        with self._shared_temp_dir() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            dcp.save({"t": torch.randn(4, 4).npu()}, storage_writer=writer)

            local_id = str(writer.storage_meta().checkpoint_id)
            gathered: List[Optional[str]] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local_id)
            for cid in gathered:
                self.assertEqual(cid, gathered[0])

    @with_comms
    @skipIfUnsupportMultiNPU(2)
    def test_storage_meta_save_id_changes_after_reset_distributed(self) -> None:
        with self._shared_temp_dir() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            dcp.save({"t": torch.randn(4, 4).npu()}, storage_writer=writer)
            save_id_1 = writer.storage_meta().save_id

            dist.barrier()
            writer.reset(checkpoint_id=temp_dir)
            dcp.save({"t": torch.randn(4, 4).npu()}, storage_writer=writer)
            save_id_2 = writer.storage_meta().save_id

            self.assertNotEqual(save_id_1, save_id_2)

    @with_comms
    @skipIfUnsupportMultiNPU(2)
    def test_storage_meta_returned_in_distributed_save(self) -> None:
        with self._shared_temp_dir() as temp_dir:
            writer = FileSystemWriter(temp_dir)
            dcp.save(
                {f"rank_{dist.get_rank()}": torch.randn(4, 4).npu()},
                storage_writer=writer,
            )

            meta = writer.storage_meta()
            self.assertIsInstance(meta, StorageMeta)
            uuid.UUID(meta.save_id)


if __name__ == "__main__":
    run_tests()

import copy
import os
import torch
from typing import Optional, Union, List
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed._shard.sharded_tensor.shard import Shard

def _patched_sharded_tensor_npu(
        self,
        device=None,
        non_blocking=False,
        memory_format=torch.preserve_format,
        process_group=None,
) -> ShardedTensor:

    if memory_format not in (torch.preserve_format, torch.contiguous_format):
        raise RuntimeError(
            "Only `torch.contiguous_format` or `torch.preserve_format` is supported!"
        )

    if device is not None:
        # device_idx = _npu_device_normalization("npu", device)
        # device = torch.device(f"npu:{device_idx}")
        device = torch.device(device) if isinstance(device, str) else device
        assert (
                isinstance(device, torch.device)
                and device.index is None and device.type == "npu"
        ), (
            """Only device without device id (e.g. "npu") is expected for ShardedTensor!"""
        )

    current_device = torch.device(torch.npu.current_device())

    list_shards: List[Shard] = []
    for idx, shard in enumerate(self._local_shards):
        npu_tensor = shard.tensor.npu(
            device=current_device,
            non_blocking=non_blocking,
            memory_format=memory_format,
        )
        metadata = copy.deepcopy(shard.metadata)
        metadata.placement._device = current_device
        list_shards.append(Shard(npu_tensor, metadata))

    st_meta = copy.deepcopy(self.metadata())
    for meta in st_meta.shards_metadata:
        if meta.placement.device().type != "npu":
            meta.placement._device = current_device

    pg = self._process_group if process_group is None else process_group
    st_npu = ShardedTensor._init_from_local_shards_and_global_metadata(
        list_shards,
        sharded_tensor_metadata=st_meta,
        process_group=pg,
        init_rrefs=self._init_rrefs,
    )

    return st_npu


def _apply_sharded_tensor_npu_patch():
    if torch.__version__ < "2.10":
        if not hasattr(ShardedTensor, "npu"):
            ShardedTensor.npu = _patched_sharded_tensor_npu
        else:
            print(" Override existing ShardedTensor.npu() method")

_apply_sharded_tensor_npu_patch()
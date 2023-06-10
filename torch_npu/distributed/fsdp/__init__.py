import torch
import torch_npu
from .flat_param import FlatParameter
from .fully_sharded_data_parallel import (
    BackwardPrefetch,
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel,
    LocalStateDictConfig,
    MixedPrecision,
    OptimStateKeyType,
    ShardingStrategy,
    StateDictType,
)
from .wrap import ParamExecOrderWrapPolicy


def apply_fsdp_init():
    torch.distributed.fsdp.FlatParameter = FlatParameter
    torch.distributed.fsdp.BackwardPrefetch = BackwardPrefetch
    torch.distributed.fsdp.CPUOffload = CPUOffload
    torch.distributed.fsdp.FullStateDictConfig = FullStateDictConfig
    torch.distributed.fsdp.FullyShardedDataParallel = FullyShardedDataParallel
    torch.distributed.fsdp.LocalStateDictConfig = LocalStateDictConfig
    torch.distributed.fsdp.MixedPrecision = MixedPrecision
    torch.distributed.fsdp.OptimStateKeyType = OptimStateKeyType
    torch.distributed.fsdp.ShardingStrategy = ShardingStrategy
    torch.distributed.fsdp.StateDictType = StateDictType
    torch.distributed.fsdp.ParamExecOrderWrapPolicy = ParamExecOrderWrapPolicy


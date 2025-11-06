import torch
from torch import nn
from torch.distributed._tensor import Dtensor, distribute_tensor, Replicate, Shard, DeviceMesh
from torch_npu.testing._internal.common_dtensor import NPUDTensorTestBase

import torch_npu
from torch_npu.testing.testcase import run_tests
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU


class RotaryPositionEmbeddingDTensor(nn.Module):
    """
    专门为DTensor优化的RoPE模块，支持分布式训练
    """
    def __init__(self):
        super().__init__()
        
    def forward(self, x, cos, sin):
        """
        前向传播：支持DTensor输入
        x: DTensor [B, S, N, D] or [S, B, N, D] or [B, N, S, D]
        cos: DTensor [1, S, 1, D] / [B, S, N, D] / [B, S, 1, D]  or
            [S, 1, 1, D] / [S, B, 1, D] / [S, B, N, D] or
            [1, 1, S, D] / [B, 1, S, D] / [B, N, S, D]
        sin: DTensor, the same with cos.
        """
        # 检查输入是否为DTensor
        if not isinstance(x, DTensor):
            raise ValueError("输入x必须是DTensor")
        if not isinstance(cos, DTensor):
            raise ValueError("输入cos必须是DTensor") 
        if not isinstance(sin, DTensor):
            raise ValueError("输入sin必须是DTensor")
            
        # 获取设备网格和放置策略
        device_mesh = x.device_mesh
        x_placements = x.placements
        cos_placements = cos.placements
        sin_placements = sin.placements
        
        # 转换为本地张量进行计算
        x_local = x.to_local()
        cos_local = cos.to_local() 
        sin_local = sin.to_local()
        # 确保张量在NPU上（如果尚未在NPU）
        if not x_local.is_npu:
            x_local = x_local.npu()
        if not cos_local.is_npu:
            cos_local = cos_local.npu()
        if not sin_local.is_npu:
            sin_local = sin_local.npu()
        
        # 应用RoPE计算（小算子拼接）
        D = x_local.size(-1)
        x1, x2 = torch.chunk(x_local, chunks=2, dim=-1)
        if not x1.is_npu:
            x1 = x1.npu()
        if not x2.is_npu:
            x2 = x2.npu()
        
        cos1, cos2 = torch.chunk(cos_local, chunks=2, dim=-1)
        sin1, sin2 = torch.chunk(sin_local, chunks=2, dim=-1)
        if not cos1.is_npu:
            cos1 = cos1.npu()
        if not cos2.is_npu:
            cos2 = cos2.npu()
        if not sin1.is_npu:
            sin1 = sin1.npu()
        if not sin2.is_npu:
            sin2 = sin2.npu()
        # RoPE核心计算
        rotated_x1 = x1 * cos1 - x2 * sin1
        rotated_x2 = x2 * cos2 + x1 * sin2
        output_local = torch.cat([rotated_x1, rotated_x2], dim=-1)
        
        # 将结果转换回DTensor，保持原始放置策略
        output = DTensor.from_local(output_local, device_mesh, x_placements)
        return output

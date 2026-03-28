# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.tensor.DTensor._local_tensor 接口的功能正确性
API 名称：torch.distributed.tensor.DTensor._local_tensor
API 签名：属性，返回当前 rank 上的本地 torch.Tensor

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | 标量 tensor、常规 shape                                      | 已覆盖                                         |
| 枚举选项         | Replicate、Shard(0/1/-1)、run_check                          | 已覆盖                                         |
| 参数类型         | from_local / distribute_tensor 构造路径、多 dtype           | 已覆盖：f32/bf16/i32                           |
| 传参与不传参     | from_local 默认与 run_check=True；distribute 全局张量        | 已覆盖                                         |
| 等价类/边界值    | 1D/2D/3D、大 shape、非整除 shard + 显式 shape                 | 已覆盖                                         |
| 正常传参场景     | _local_tensor 的 shape/dtype/device 与 rank 语义一致         | 已覆盖                                         |
| 异常传参场景     | N/A（非法 mesh/placement 依赖版本，未构造不稳定负例）         | 未覆盖                                         |

未覆盖项及原因：
- Partial 与高维 mesh 组合：场景复杂，单测保持可读性未展开
- _local_tensor 赋值等未定义行为：不测

注意：本测试仅验证功能正确性（本地 tensor 元信息合理），
     不做跨 rank 数值全量校验。
"""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from typing import Final
import pytest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor, DeviceMesh, distribute_tensor
from torch.distributed.tensor.placement_types import Replicate, Shard

DEVICE_TYPE: Final = "npu"
BACKEND: Final = "hccl"
WORLD_SIZE: Final = 2

ScenarioFn = Callable[[int, int], None]


def _free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return str(s.getsockname()[1])


def _setup_device(rank: int) -> None:
    os.environ["HCCL_WHITELIST_DISABLE"] = "1"
    torch.npu.set_device(rank)


def _mesh(world_size: int) -> DeviceMesh:
    return DeviceMesh(DEVICE_TYPE, torch.arange(world_size))


def _expect_local_device(t: torch.Tensor, rank: int) -> None:
    assert t.device == torch.device(DEVICE_TYPE, rank)


# --- scenarios (rank, world_size) -------------------------------------------


def _scn_replicate_1d(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    lt = dt._local_tensor
    assert lt.shape == (4,) and lt.dtype == torch.float32
    _expect_local_device(lt, rank)


def _scn_replicate_2d(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, 4, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    lt = dt._local_tensor
    assert lt.shape == (4, 4) and lt.dtype == torch.float32
    _expect_local_device(lt, rank)


def _scn_replicate_3d(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(2, 3, 4, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    assert dt._local_tensor.shape == (2, 3, 4)
    _expect_local_device(dt._local_tensor, rank)


def _scn_replicate_scalar(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.tensor(3.14, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    assert dt._local_tensor.shape == ()
    _expect_local_device(dt._local_tensor, rank)


def _scn_replicate_large(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(1024, 1024, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    assert dt._local_tensor.shape == (1024, 1024)
    _expect_local_device(dt._local_tensor, rank)


def _scn_replicate_bf16(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, dtype=torch.bfloat16, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    assert dt._local_tensor.dtype == torch.bfloat16
    _expect_local_device(dt._local_tensor, rank)


def _scn_replicate_int32(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, dtype=torch.int32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    assert dt._local_tensor.dtype == torch.int32
    _expect_local_device(dt._local_tensor, rank)


def _scn_from_local_run_check(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.arange(4, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()], run_check=True)
    assert dt._local_tensor.shape == (4,)
    _expect_local_device(dt._local_tensor, rank)


def _scn_distribute_replicate(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    global_t = torch.ones(3, 5, dtype=torch.float32, device=DEVICE_TYPE)
    dt = distribute_tensor(global_t, mesh, [Replicate()])
    lt = dt._local_tensor
    assert lt.shape == (3, 5) and lt.dtype == torch.float32
    _expect_local_device(lt, rank)


def _scn_shard_dim0_1d_even(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.full((4,), float(rank + 1), dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Shard(0)])
    lt = dt._local_tensor
    assert lt.shape == (4,) and lt.dtype == torch.float32
    _expect_local_device(lt, rank)


def _scn_shard_dim0_2d_even(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, 4, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Shard(0)])
    assert dt._local_tensor.shape == (4, 4)
    _expect_local_device(dt._local_tensor, rank)


def _scn_shard_dim1_2d_even(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, 2, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Shard(1)])
    assert dt._local_tensor.shape == (4, 2)
    _expect_local_device(dt._local_tensor, rank)


def _scn_shard_neg_dim(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, 2, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Shard(-1)])
    assert dt._local_tensor.shape == (4, 2)
    _expect_local_device(dt._local_tensor, rank)


def _scn_shard_dim0_uneven(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    if rank == 0:
        local = torch.ones(4, dtype=torch.float32, device=DEVICE_TYPE)
    else:
        local = torch.ones(3, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(
        local,
        mesh,
        [Shard(0)],
        shape=torch.Size([7]),
        stride=(1,),
    )
    lt = dt._local_tensor
    assert lt.shape == (4,) if rank == 0 else (3,)
    _expect_local_device(lt, rank)


def _scn_replicate_twice_read(rank: int, ws: int) -> None:
    mesh = _mesh(ws)
    local = torch.ones(4, dtype=torch.float32, device=DEVICE_TYPE)
    dt = DTensor.from_local(local, mesh, [Replicate()])
    a, b = dt._local_tensor, dt._local_tensor
    assert a.shape == b.shape and a.dtype == b.dtype
    _expect_local_device(a, rank)


SCENARIOS: dict[str, ScenarioFn] = {
    "replicate_1d": _scn_replicate_1d,
    "replicate_2d": _scn_replicate_2d,
    "replicate_3d": _scn_replicate_3d,
    "replicate_scalar": _scn_replicate_scalar,
    "replicate_large": _scn_replicate_large,
    "replicate_bf16": _scn_replicate_bf16,
    "replicate_int32": _scn_replicate_int32,
    "from_local_run_check": _scn_from_local_run_check,
    "distribute_replicate": _scn_distribute_replicate,
    "shard_dim0_1d_even": _scn_shard_dim0_1d_even,
    "shard_dim0_2d_even": _scn_shard_dim0_2d_even,
    "shard_dim1_2d_even": _scn_shard_dim1_2d_even,
    "shard_neg_dim": _scn_shard_neg_dim,
    "shard_dim0_uneven": _scn_shard_dim0_uneven,
    "replicate_twice_read": _scn_replicate_twice_read,
}


def _worker(rank: int, world_size: int, port: str, scenario: str) -> None:
    _setup_device(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    dist.init_process_group(backend=BACKEND, rank=rank, world_size=world_size)
    try:
        SCENARIOS[scenario](rank, world_size)
    finally:
        dist.destroy_process_group()


def _run_scenario(scenario: str) -> None:
    port = _free_port()
    mp.spawn(
        _worker,
        args=(WORLD_SIZE, port, scenario),
        nprocs=WORLD_SIZE,
        join=True,
    )


@pytest.mark.parametrize("scenario", tuple(SCENARIOS.keys()))
def test_local_tensor_scenario(scenario: str) -> None:
    """按场景表驱动：各 rank 上校验 _local_tensor 的 shape/dtype/device。"""
    _run_scenario(scenario)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

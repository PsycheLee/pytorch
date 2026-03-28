# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.Work.wait 方法在不同场景下的功能正确性
API 名称：torch.distributed.Work.wait
API 签名：wait(self, timeout=...) -> bool

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | 默认 wait()；同一 Work 多次 wait                              | 已覆盖                                         |
| 枚举选项         | all_reduce / broadcast / all_gather、自定义子组               | 已覆盖                                         |
| 参数类型         | Work.wait 返回 bool；Tensor dtype                           | 已覆盖：float32/bfloat16                       |
| 传参与不传参     | 异步 op 返回 Work 后调用 wait                                 | 已覆盖                                         |
| 等价类/边界值    | 大 tensor、子组 all_reduce                                    | 已覆盖                                         |
| 正常传参场景     | wait 返回 True，集合完成后 tensor 形态保持                    | 已覆盖                                         |
| 异常传参场景     | N/A（未构造超时失败等稳定负例）                               | 未覆盖                                         |

未覆盖项及原因：
- 超时失败路径：需精确时序，环境难以稳定复现
- 后端异常：模拟成本高
- get_future()：与后端能力相关，非本文件重点

注意：本测试仅验证功能正确性（wait 成功返回 True、张量元信息合理），
     不做精细数值校验。
"""


import os
import socket
from collections.abc import Callable
import pytest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


DEVICE_TYPE = "npu"
BACKEND = "hccl"
WORLD_SIZE = 2

pytestmark = pytest.mark.timeout(600)

ScenarioFn = Callable[[int, int], None]


def _free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return str(s.getsockname()[1])


def _setup_device(rank: int) -> None:
    os.environ["HCCL_WHITELIST_DISABLE"] = "1"
    torch.npu.set_device(rank)


def _init_dist(rank: int, world_size: int, port: str) -> None:
    _setup_device(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    dist.init_process_group(backend=BACKEND, rank=rank, world_size=world_size)


def _ones(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.ones(shape, dtype=dtype, device=DEVICE_TYPE)


# --- scenarios ----------------------------------------------------------------


def _scn_all_reduce(rank: int, world_size: int) -> None:
    tensor = _ones(4, 4)
    work = dist.all_reduce(tensor, async_op=True)
    assert isinstance(work, dist.Work)
    assert work.wait() is True
    assert tensor.shape == (4, 4)


def _scn_broadcast(rank: int, world_size: int) -> None:
    tensor = _ones(4, 4)
    work = dist.broadcast(tensor, src=0, async_op=True)
    assert isinstance(work, dist.Work)
    assert work.wait() is True
    assert tensor.shape == (4, 4)


def _scn_all_gather(rank: int, world_size: int) -> None:
    tensor = _ones(4)
    tensor_list = [_ones(4) * 0 for _ in range(world_size)]
    work = dist.all_gather(tensor_list, tensor, async_op=True)
    assert isinstance(work, dist.Work)
    assert work.wait() is True
    assert all(t.shape == (4,) for t in tensor_list)


def _scn_wait_twice(rank: int, world_size: int) -> None:
    tensor = _ones(4)
    work = dist.all_reduce(tensor, async_op=True)
    assert isinstance(work, dist.Work)
    assert work.wait() is True
    assert work.wait() is True


def _scn_dtype_float32(rank: int, world_size: int) -> None:
    tensor = _ones(8, dtype=torch.float32)
    work = dist.all_reduce(tensor, async_op=True)
    assert work.wait() is True
    assert tensor.dtype == torch.float32


def _scn_dtype_bfloat16(rank: int, world_size: int) -> None:
    tensor = _ones(8, dtype=torch.bfloat16)
    work = dist.all_reduce(tensor, async_op=True)
    assert work.wait() is True
    assert tensor.dtype == torch.bfloat16


def _scn_large_tensor(rank: int, world_size: int) -> None:
    tensor = _ones(1024, 1024)
    work = dist.all_reduce(tensor, async_op=True)
    assert work.wait() is True
    assert tensor.shape == (1024, 1024)


def _scn_custom_group(rank: int, world_size: int) -> None:
    sub_group = dist.new_group(ranks=list(range(world_size)))
    tensor = _ones(4)
    work = dist.all_reduce(tensor, group=sub_group, async_op=True)
    assert isinstance(work, dist.Work)
    assert work.wait() is True


SCENARIOS: dict[str, ScenarioFn] = {
    "all_reduce": _scn_all_reduce,
    "broadcast": _scn_broadcast,
    "all_gather": _scn_all_gather,
    "wait_twice": _scn_wait_twice,
    "dtype_float32": _scn_dtype_float32,
    "dtype_bfloat16": _scn_dtype_bfloat16,
    "large_tensor": _scn_large_tensor,
    "custom_group": _scn_custom_group,
}

SCENARIO_ORDER: tuple[str, ...] = tuple(SCENARIOS.keys())


def _worker(rank: int, world_size: int, port: str, scenario: str) -> None:
    _init_dist(rank, world_size, port)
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


@pytest.mark.parametrize("scenario", SCENARIO_ORDER)
def test_work_wait_scenario(scenario: str) -> None:
    """多进程 HCCL 下按场景校验 Work.wait()。"""
    _run_scenario(scenario)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

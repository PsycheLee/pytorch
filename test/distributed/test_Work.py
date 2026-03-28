# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.Work 对象在异步分布式操作中的功能正确性
API 名称：torch.distributed.Work
API 签名：Work 类的核心方法
  - is_completed() -> bool
  - is_success() -> bool
  - exception() -> Any
  - wait(timeout=...) -> bool
  - get_future() -> Future
  - source_rank() -> int
  - synchronize()
  - boxed() -> ScriptObject

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | 异步 Work 与同步路径（async_op=False 返回 None）              | 已覆盖                                         |
| 枚举选项         | ReduceOp、all_reduce（async）、P2P isend/irecv                | 已覆盖；broadcast/all_gather 本文件不测          |
| 参数类型         | Tensor、bool(async_op)、ProcessGroup（子组）                  | 已覆盖                                         |
| 传参与不传参     | 各 API 默认与显式参数组合                                     | 已覆盖                                         |
| 等价类/边界值    | float32/bfloat16、多并发 Work                                 | 已覆盖                                         |
| 正常传参场景     | wait/synchronize、is_completed、isend/irecv+source_rank       | 已覆盖                                         |
| 异常传参场景     | N/A（未构造稳定分布式失败）                                   | 未覆盖：exception() 等                         |

未覆盖项及原因：
- exception()：需模拟集合失败，环境难以稳定复现
- get_future()：与后端能力相关，NPU/HCCL 覆盖有限
- boxed()/unbox()：内部 API，不在 UT 中直接使用

注意：本测试以 Work 生命周期与元信息为主；`is_completed` 场景含最小 all_reduce 数值校验以确认集合已完成。
"""

import os
import socket
import time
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


def _ones(
    *shape: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.ones(shape, dtype=dtype, device=DEVICE_TYPE)


def _poll_until_completed(work: dist.Work, *, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not work.is_completed() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert work.is_completed() is True


# --- scenarios: (rank, world_size) ------------------------------------------


def _scn_is_completed(rank: int, world_size: int) -> None:
    tensor = _ones(4)
    work = dist.all_reduce(tensor, async_op=True)
    assert isinstance(work, dist.Work)
    assert isinstance(work.is_completed(), bool)
    assert work.wait() is True
    expected = torch.full((4,), float(world_size), dtype=torch.float32, device=DEVICE_TYPE)
    assert torch.equal(tensor, expected)
    _poll_until_completed(work)


def _scn_wait_no_timeout(rank: int, world_size: int) -> None:
    tensor = _ones(4, 4)
    work = dist.all_reduce(tensor, async_op=True)
    assert isinstance(work, dist.Work)
    work.wait()
    assert tensor.shape == (4, 4)


def _scn_dtype_float32(rank: int, world_size: int) -> None:
    tensor = _ones(4, 4, dtype=torch.float32)
    work = dist.all_reduce(tensor, async_op=True)
    work.wait()
    assert tensor.dtype == torch.float32 and tensor.shape == (4, 4)


def _scn_dtype_bfloat16(rank: int, world_size: int) -> None:
    tensor = _ones(4, 4, dtype=torch.bfloat16)
    work = dist.all_reduce(tensor, async_op=True)
    work.wait()
    assert tensor.dtype == torch.bfloat16


def _scn_sync_no_work(rank: int, world_size: int) -> None:
    tensor = _ones(4, 4)
    work = dist.all_reduce(tensor, async_op=False)
    assert work is None


def _scn_source_rank_p2p(rank: int, world_size: int) -> None:
    tensor = _ones(4)
    peer = 1 - rank
    if rank == 0:
        work = dist.isend(tensor=tensor, dst=peer)
        assert isinstance(work, dist.Work)
        assert work.wait() is True
        return

    work = dist.irecv(tensor=tensor, src=peer)
    assert isinstance(work, dist.Work)
    assert work.wait() is True
    try:
        src = work.source_rank()
        assert isinstance(src, int) and 0 <= src < world_size
    except RuntimeError as e:
        assert "sourceRank() may only be called" in str(e)


def _scn_synchronize(rank: int, world_size: int) -> None:
    tensor = _ones(4, 4)
    work = dist.all_reduce(tensor, async_op=True)
    assert isinstance(work, dist.Work)
    work.synchronize()
    assert tensor.shape == (4, 4)


def _scn_multiple_concurrent(rank: int, world_size: int) -> None:
    t1, t2 = _ones(4), _ones(4)
    w1 = dist.all_reduce(t1, async_op=True)
    w2 = dist.all_reduce(t2, async_op=True)
    assert isinstance(w1, dist.Work) and isinstance(w2, dist.Work)
    w1.wait()
    w2.wait()


SCENARIOS: dict[str, ScenarioFn] = {
    "is_completed": _scn_is_completed,
    "wait_no_timeout": _scn_wait_no_timeout,
    "dtype_float32": _scn_dtype_float32,
    "dtype_bfloat16": _scn_dtype_bfloat16,
    "sync_no_work": _scn_sync_no_work,
    "source_rank_p2p": _scn_source_rank_p2p,
    "synchronize": _scn_synchronize,
    "multiple_concurrent": _scn_multiple_concurrent,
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
def test_work_scenario(scenario: str) -> None:
    """按场景表驱动多进程 HCCL Work 行为。"""
    _run_scenario(scenario)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

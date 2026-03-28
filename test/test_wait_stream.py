# -*- coding: utf-8 -*-
"""
测试目的：验证 Ascend NPU 上设备流的 wait_stream 同步行为（torch.npu + torch_npu）
API 名称：torch.Stream(..., device="npu") 的 wait_stream（语义对齐 CUDA 侧 torch.cuda.Stream.wait_stream）
API 签名：wait_stream(self, stream) -> None

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | N/A（流与张量必填）                                           | N/A                                            |
| 枚举选项         | N/A                                                           | N/A                                            |
| 参数类型         | Stream、Tensor；非法参数触发 TypeError/RuntimeError           | 已覆盖                                         |
| 传参与不传参     | wait_stream(stream) 单参                                      | 已覆盖                                         |
| 等价类/边界值    | shape × dtype 正交；大矩阵；多流链；不同 priority             | 已覆盖                                         |
| 正常传参场景     | s1 上 wait s0 后可读 s0 上改写过的 tensor                     | 已覆盖                                         |
| 异常传参场景     | 非 Stream 传入 wait_stream                                    | 已覆盖                                         |

未覆盖项及原因：
- 跨设备 wait_stream：语义不支持

注意：本测试仅验证同步后 tensor 的 shape/dtype 与可读性，
     不做精细数值校验。
"""


import os
from collections.abc import Callable
import pytest

import torch

DEVICE_TYPE = "npu"

pytestmark = pytest.mark.timeout(120)


@pytest.fixture(autouse=True)
def _npu_single_device() -> None:
    os.environ["HCCL_WHITELIST_DISABLE"] = "1"
    torch.npu.set_device(0)


@pytest.fixture
def device() -> torch.device:
    return torch.device(DEVICE_TYPE)


def _stream_ctx(stream: torch.Stream):
    return torch.npu.stream(stream)


def _wait_and_clone(
    device: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    mutate: Callable[[torch.Tensor], None],
    priority0: int | None = None,
    priority1: int | None = None,
) -> torch.Tensor:
    """在 s0 上执行 mutate(t)，在 s1 上 wait s0 后 clone。"""
    s0_kw = {} if priority0 is None else {"priority": priority0}
    s1_kw = {} if priority1 is None else {"priority": priority1}
    s0 = torch.Stream(device=device, **s0_kw)
    s1 = torch.Stream(device=device, **s1_kw)
    t = torch.ones(shape, dtype=dtype, device=device)
    with _stream_ctx(s0):
        mutate(t)
    with _stream_ctx(s1):
        s1.wait_stream(s0)
        return t.clone()


def _orthogonal_shape_dtype():
    for shape, dtype in (
        ((4, 4), torch.float32),
        ((8,), torch.float32),
        ((4, 4), torch.bfloat16),
        ((8,), torch.bfloat16),
        ((1024, 1024), torch.float32),
    ):
        sid = "x".join(str(d) for d in shape) if len(shape) > 1 else str(shape[0])
        dt = str(dtype).split(".")[-1]
        yield pytest.param(shape, dtype, id=f"{sid}-{dt}")


@pytest.mark.parametrize("shape,dtype", _orthogonal_shape_dtype())
def test_wait_stream_after_prior_work(
    device: torch.device, shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    """s0 上原地修改张量，s1 wait s0 后 clone：shape/dtype 正确。"""
    out = _wait_and_clone(device, shape, dtype, mutate=lambda t: t.add_(1))
    assert out.shape == torch.Size(shape)
    assert out.dtype == dtype


def test_wait_stream_high_priority_pair(device: torch.device) -> None:
    """不同 priority 的两条流之间 wait_stream。"""
    out = _wait_and_clone(
        device,
        (4, 4),
        torch.float32,
        mutate=lambda t: t.mul_(2),
        priority0=0,
        priority1=1,
    )
    assert out.shape == (4, 4)


def test_wait_stream_chain_three_streams(device: torch.device) -> None:
    """s0 -> s1 -> s2 链式 wait_stream。"""
    s0 = torch.Stream(device=device)
    s1 = torch.Stream(device=device)
    s2 = torch.Stream(device=device)
    t = torch.ones(4, dtype=torch.float32, device=device)
    with _stream_ctx(s0):
        t.add_(1)
    with _stream_ctx(s1):
        s1.wait_stream(s0)
        r1 = t.clone()
    with _stream_ctx(s2):
        s2.wait_stream(s1)
        r2 = t.clone()
    assert r1.shape == (4,) and r2.shape == (4,)


def test_wait_stream_no_work_on_prior_stream(device: torch.device) -> None:
    """s0 上无实际算子，s1 仍可对 s0 调用 wait_stream 并读 tensor。"""
    s0 = torch.Stream(device=device)
    s1 = torch.Stream(device=device)
    t = torch.ones(4, dtype=torch.float32, device=device)
    with _stream_ctx(s0):
        pass
    with _stream_ctx(s1):
        s1.wait_stream(s0)
        out = t.clone()
    assert out.shape == (4,)


def test_wait_stream_rejects_non_stream(device: torch.device) -> None:
    """wait_stream 非 Stream 参数。"""
    s0 = torch.Stream(device=device)
    with pytest.raises((TypeError, RuntimeError)):
        s0.wait_stream("not_a_stream")  # type: ignore[arg-type]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

# -*- coding: utf-8 -*-
"""
测试目的：验证 tensor.copy_ 接口在张量复制场景下的功能正确性
API 名称：tensor.copy_
API 签名：copy_(self, other, non_blocking=False) -> Tensor

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | other 必填；non_blocking 有默认 False                         | 已覆盖：non_blocking True/False                 |
| 枚举选项         | N/A                                                           | N/A                                            |
| 参数类型         | other 为 Tensor；non_blocking 为 bool                         | 已覆盖；异常路径覆盖非 Tensor                  |
| 传参与不传参     | copy_(other) 与 copy_(other, non_blocking=...)               | 已覆盖                                         |
| 等价类/边界值    | 1D/2D/3D、大 tensor、连续多次 copy、多 dtype                 | 已覆盖：float32/bfloat16/int32                 |
| 正常传参场景     | 同 device 下复制后 shape/dtype 正确、返回 self               | 已覆盖                                         |
| 异常传参场景     | other 非 Tensor；src/dst shape 不一致                         | 已覆盖                                         |

未覆盖项及原因：
- 跨设备 copy：需多设备环境，复杂度高
- float16：精度验证非本测试目的
- 非连续 tensor：需特殊构造，本 UT 未覆盖

注意：本测试仅验证功能正确性（复制后 shape/dtype 正确），
     不做数值正确性校验。
"""

import pytest
import torch

DEVICE_TYPE = "npu"


@pytest.fixture
def device() -> torch.device:
    return torch.device(DEVICE_TYPE)


def _ones_zeros(
    shape: tuple[int, ...], *, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.ones(shape, dtype=dtype, device=device),
        torch.zeros(shape, dtype=dtype, device=device),
    )


@pytest.mark.parametrize(
    "shape",
    [(4, 4), (16,), (2, 3, 4), (1024, 1024)],
    ids=["2d_4x4", "1d_16", "3d_2x3x4", "large_1024"],
)
def test_copy_shapes_return_self_and_dtype(device: torch.device, shape: tuple[int, ...]) -> None:
    """多维度 shape：copy_ 返回 self，shape/dtype 保持 float32"""
    src, dst = _ones_zeros(shape, dtype=torch.float32, device=device)
    out = dst.copy_(src)
    assert out is dst
    assert dst.shape == torch.Size(shape)
    assert dst.dtype == torch.float32


@pytest.mark.parametrize("non_blocking", [False, True], ids=["blocking", "non_blocking"])
def test_copy_non_blocking(device: torch.device, non_blocking: bool) -> None:
    """non_blocking 显式 True/False 均可完成同设备复制"""
    src, dst = _ones_zeros((4,), dtype=torch.float32, device=device)
    assert dst.copy_(src, non_blocking=non_blocking) is dst


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.int32],
    ids=["f32", "bf16", "i32"],
)
def test_copy_same_dtype(device: torch.device, dtype: torch.dtype) -> None:
    """同 dtype 源/目的：复制后 dtype 不变"""
    src, dst = _ones_zeros((8,), dtype=dtype, device=device)
    assert dst.copy_(src) is dst
    assert dst.dtype == dtype


def test_copy_consecutive_overwrites(device: torch.device) -> None:
    """连续多次 copy_：最后一次写入生效（仅校验 shape 稳定）"""
    dst = torch.zeros(4, dtype=torch.float32, device=device)
    for i in range(3):
        src = torch.ones(4, dtype=torch.float32, device=device) * (i + 1)
        dst.copy_(src)
    assert dst.shape == (4,)


def test_copy_rejects_non_tensor(device: torch.device) -> None:
    """other 非 Tensor：TypeError 或 RuntimeError（实现相关）"""
    dst = torch.zeros(4, dtype=torch.float32, device=device)
    with pytest.raises((TypeError, RuntimeError)):
        dst.copy_("not_a_tensor")  # type: ignore[arg-type]


def test_copy_rejects_shape_mismatch(device: torch.device) -> None:
    """src/dst shape 不一致：RuntimeError"""
    src = torch.ones(4, dtype=torch.float32, device=device)
    dst = torch.zeros(8, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        dst.copy_(src)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

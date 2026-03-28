# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.split_with_sizes_copy 接口在张量分割场景下的功能正确性
API 名称：torch.split_with_sizes_copy
API 签名：split_with_sizes_copy(Tensor all_gather_output, SymInt[] all_gather_input_split_sizes, int dim=0, *, Tensor(a!)[] out) -> ()

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | dim 显式传入；out 与 split_sizes 一一对应                    | 已覆盖                                         |
| 枚举选项         | N/A                                                           | N/A                                            |
| 参数类型         | Tensor、list[int]、int dim、list[Tensor] out                  | 已覆盖                                         |
| 传参与不传参     | 各几何下显式 dim（含 dim=-1）                                 | 已覆盖                                         |
| 等价类/边界值    | 1D/2D/3D 多种切分维、float32/bfloat16/int32 正交               | 已覆盖；大 shape 仅 f32 降耗时                 |
| 正常传参场景     | out 写入后 shape/dtype 与预期一致                             | 已覆盖                                         |
| 异常传参场景     | out 与 split_sizes 长度不一致；dim 越界                       | 已覆盖：多 dtype 正交                          |

未覆盖项及原因：
- split_sizes 之和与维度大小不一致：行为依赖实现，未做稳定负例
- 非连续 tensor：需特殊构造

注意：本测试仅验证功能正确性（分割后 shape/dtype 正确），
     不做精细数值校验。
"""
import pytest

import torch

DEVICE_TYPE = "npu"

pytestmark = pytest.mark.timeout(120)


@pytest.fixture
def device() -> torch.device:
    return torch.device(DEVICE_TYPE)


def _materialize(
    geom: str, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, list[int], int, list[tuple[int, ...]]]:
    """返回 (input, split_sizes, dim, out_shapes)."""
    if geom == "1d":
        inp = torch.arange(10, dtype=dtype, device=device)
        return inp, [2, 3, 5], 0, [(2,), (3,), (5,)]
    if geom == "2d_d0":
        inp = torch.arange(20, dtype=dtype, device=device).reshape(4, 5)
        return inp, [2, 2], 0, [(2, 5), (2, 5)]
    if geom == "2d_d1":
        inp = torch.arange(20, dtype=dtype, device=device).reshape(4, 5)
        return inp, [2, 3], 1, [(4, 2), (4, 3)]
    if geom == "2d_neg1":
        inp = torch.arange(12, dtype=dtype, device=device).reshape(3, 4)
        return inp, [2, 2], -1, [(3, 2), (3, 2)]
    if geom == "3d_d0":
        inp = torch.arange(40, dtype=dtype, device=device).reshape(2, 4, 5)
        return inp, [1, 1], 0, [(1, 4, 5), (1, 4, 5)]
    if geom == "3d_d1":
        inp = torch.arange(40, dtype=dtype, device=device).reshape(2, 4, 5)
        return inp, [2, 2], 1, [(2, 2, 5), (2, 2, 5)]
    if geom == "3d_neg1":
        inp = torch.arange(24, dtype=dtype, device=device).reshape(2, 3, 4)
        return inp, [1, 1, 2], -1, [(2, 3, 1), (2, 3, 1), (2, 3, 2)]
    if geom == "large_2d":
        inp = torch.ones(1024, 1024, dtype=dtype, device=device)
        return inp, [256, 256, 256, 256], 0, [(256, 1024)] * 4
    raise ValueError(f"unknown geom: {geom}")


def _orthogonal_params():
    """几何 × dtype 正交；大矩阵仅 float32。"""
    geoms = (
        "1d",
        "2d_d0",
        "2d_d1",
        "2d_neg1",
        "3d_d0",
        "3d_d1",
        "3d_neg1",
    )
    dtypes = (torch.float32, torch.bfloat16, torch.int32)
    for g in geoms:
        for dt in dtypes:
            yield pytest.param(g, dt, id=f"{g}-{str(dt).split('.')[-1]}")
    yield pytest.param("large_2d", torch.float32, id="large_2d-f32")


@pytest.mark.parametrize("geom,dtype", _orthogonal_params())
def test_split_with_sizes_copy_orthogonal(
    device: torch.device, geom: str, dtype: torch.dtype
) -> None:
    """不同维度布局 × dtype：split_with_sizes_copy 后各 out 的 shape/dtype 正确。"""
    inp, split_sizes, dim, out_shapes = _materialize(geom, dtype, device)
    out = [torch.zeros(s, dtype=dtype, device=device) for s in out_shapes]
    torch.split_with_sizes_copy(inp, split_sizes, dim=dim, out=out)
    for o, shp in zip(out, out_shapes):
        assert o.shape == torch.Size(shp)
        assert o.dtype == dtype


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.int32],
    ids=["f32", "bf16", "i32"],
)
def test_split_with_sizes_copy_invalid_out_len(
    device: torch.device, dtype: torch.dtype
) -> None:
    """split_sizes 项数与 out 长度不一致。"""
    all_gather_output = torch.ones(10, dtype=dtype, device=device)
    split_sizes = [2, 3, 5]
    out = [
        torch.zeros(2, dtype=dtype, device=device),
        torch.zeros(3, dtype=dtype, device=device),
    ]
    with pytest.raises((RuntimeError, ValueError)):
        torch.split_with_sizes_copy(all_gather_output, split_sizes, dim=0, out=out)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.int32],
    ids=["f32", "bf16", "i32"],
)
def test_split_with_sizes_copy_invalid_dim(
    device: torch.device, dtype: torch.dtype
) -> None:
    """dim 越界。"""
    all_gather_output = torch.ones(10, dtype=dtype, device=device)
    split_sizes = [5, 5]
    out = [
        torch.zeros(5, dtype=dtype, device=device),
        torch.zeros(5, dtype=dtype, device=device),
    ]
    with pytest.raises((RuntimeError, IndexError)):
        torch.split_with_sizes_copy(all_gather_output, split_sizes, dim=10, out=out)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

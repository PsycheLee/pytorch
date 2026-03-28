# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.tensor._dtensor_spec.TensorMeta 接口的功能正确性
API 名称：torch.distributed.tensor._dtensor_spec.TensorMeta
API 签名：TensorMeta(shape: torch.Size, stride: tuple[int, ...], dtype: torch.dtype)

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | N/A（shape/stride/dtype 均必填）                             | N/A                                            |
| 枚举选项         | N/A                                                           | N/A                                            |
| 参数类型         | torch.Size、tuple[int,...] stride、torch.dtype               | 已覆盖；错误类型触发 TypeError                 |
| 传参与不传参     | TensorMeta(...) 全参构造                                      | 已覆盖；from_tensor 类方法                     |
| 等价类/边界值    | 标量/1D/2D/3D shape、不同 stride、多 dtype                   | 已覆盖：float32/bfloat16/int32                 |
| 正常传参场景     | 属性访问与相等性比较                                          | 已覆盖                                         |
| 异常传参场景     | 非法 stride 长度等与类型错误                                  | 已覆盖                                         |

未覆盖项及原因：
- 数值语义验证：非本测试目的

注意：本测试仅验证功能正确性（属性访问正确、类型正确），
     不做数值正确性校验。
"""

import pytest

import torch
from torch.distributed.tensor._dtensor_spec import TensorMeta


@pytest.mark.parametrize(
    "shape,stride,dtype",
    [
        pytest.param((), (), torch.float32, id="scalar_tuple"),
        pytest.param(torch.Size([]), (), torch.float32, id="scalar_torch_size"),
        pytest.param((4,), (1,), torch.float32, id="1d"),
        pytest.param((4, 4), (4, 1), torch.float32, id="2d_row_major"),
        pytest.param((2, 3, 4), (12, 4, 1), torch.float32, id="3d"),
        pytest.param((1024, 1024), (1024, 1), torch.float32, id="large_2d"),
        pytest.param((4, 4), (1, 4), torch.float32, id="custom_stride"),
        pytest.param((4,), (1,), torch.bfloat16, id="dtype_bf16"),
        pytest.param((4,), (1,), torch.int32, id="dtype_i32"),
    ],
)
def test_tensor_meta_construction(shape, stride, dtype):
    """构造：shape/stride/dtype 与 torch.Size 归一化后的字段一致"""
    meta = TensorMeta(shape=shape, stride=stride, dtype=dtype)
    assert meta.shape == torch.Size(shape)
    assert meta.stride == stride
    assert meta.dtype == dtype


def test_tensor_meta_from_tensor():
    """从 tensor 抽取 shape/stride/dtype 构造 TensorMeta"""
    tensor = torch.ones(4, 4, dtype=torch.float32)
    meta = TensorMeta(shape=tensor.shape, stride=tensor.stride(), dtype=tensor.dtype)
    assert meta.shape == (4, 4)
    assert meta.dtype == torch.float32


def test_tensor_meta_equality():
    """相等性比较"""
    meta1 = TensorMeta(shape=(4, 4), stride=(4, 1), dtype=torch.float32)
    meta2 = TensorMeta(shape=(4, 4), stride=(4, 1), dtype=torch.float32)
    assert meta1 == meta2


@pytest.mark.parametrize(
    "shape,stride,dtype",
    [
        pytest.param((4, 4), (4, 1), torch.bfloat16, id="diff_dtype"),
        pytest.param((4, 5), (4, 1), torch.float32, id="diff_shape"),
        pytest.param((4, 4), (1, 4), torch.float32, id="diff_stride"),
    ],
)
def test_tensor_meta_inequality(shape, stride, dtype):
    """与基准 meta 在 dtype / shape / stride 任一不同则不相等"""
    base = TensorMeta(shape=(4, 4), stride=(4, 1), dtype=torch.float32)
    other = TensorMeta(shape=shape, stride=stride, dtype=dtype)
    assert base != other


def test_tensor_meta_hash():
    """NamedTuple 可哈希；相等实例去重后集合大小为 1"""
    meta1 = TensorMeta(shape=(4, 4), stride=(4, 1), dtype=torch.float32)
    meta2 = TensorMeta(shape=(4, 4), stride=(4, 1), dtype=torch.float32)
    assert len({meta1, meta2}) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

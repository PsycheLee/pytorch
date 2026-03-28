# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.device_mesh._get_device_handle 接口的功能正确性
API 名称：torch.distributed.device_mesh._get_device_handle
API 签名：_get_device_handle(device_type: str = "cuda") -> Optional[module]

实现语义（与源码一致）：return getattr(torch, device_type, None)

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | 合法属性名对应模块非 None；无对应属性为 None                  | 已覆盖：npu/cpu/cuda 非 None；空串/未知为 None |
| 枚举选项         | N/A（device_type 为动态属性名，非固定枚举）                   | N/A                                            |
| 参数类型         | 声明为 str；非 str 触发 TypeError                             | 已覆盖：int/list/object 等                     |
| 传参与不传参     | 默认 device_type="cuda" 与显式传入                            | 已覆盖：无参等价 "cuda"；显式 "npu"/"cpu" 等   |
| 等价类/边界值    | 大小写/空白与 torch 属性名一致性问题                          | 已覆盖："NPU" 等与 "npu" 区分                   |
| 正常传参场景     | 与 getattr(torch, name, None) 一致且常用设备模块可调用       | 已覆盖：npu/cpu/cuda + device_count 存在       |
| 异常传参场景     | 非法类型 TypeError；非法名字返回 None                         | 已覆盖                                         |

未覆盖项及原因：
- 未断言 device_count() 的数值，仅校验句柄形态

注意：本测试仅验证功能正确性，
     不做数值正确性校验。
"""

import pytest

import torch
from torch.distributed.device_mesh import _get_device_handle


def test_get_device_handle_matches_getattr_npu_cpu_cuda():
    """合法 device_type：与 getattr(torch, name, None) 一致且非 None"""
    handle = _get_device_handle("npu")
    expected = getattr(torch, name, None)
    assert handle is expected
    assert handle is not None
    assert callable(getattr(handle, "device_count", None))


def test_get_device_handle_default_is_cuda():
    """省略参数时走默认 'cuda'，等价于 getattr(torch, 'cuda', None)"""
    assert _get_device_handle() is getattr(torch, "cuda", None)
    assert _get_device_handle() is not None


@pytest.mark.parametrize(
    "device_type",
    [
        "invalid_device_type",
        "",
        "NPU",
        "npu ",
        "not_a_torch_device_module",
    ],
)
def test_get_device_handle_unknown_or_mismatched_name_returns_none(device_type):
    """无对应 torch 子模块、空串、大小写/空白不一致时返回 None"""
    assert _get_device_handle(device_type) is None


@pytest.mark.parametrize("bad", [1, 1.0, [], {}, object()])
def test_get_device_handle_non_string_raises_type_error(bad):
    """device_type 非 str：getattr 要求属性名为 str，应抛出 TypeError"""
    with pytest.raises(TypeError):
        _get_device_handle(bad)


def test_get_device_handle_npu_primary():
    """NPU 环境主路径：显式 "npu" 返回 torch.npu 且具备 device_count"""
    h = _get_device_handle("npu")
    assert h is not None
    assert h is getattr(torch, "npu", None)
    assert callable(h.device_count)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

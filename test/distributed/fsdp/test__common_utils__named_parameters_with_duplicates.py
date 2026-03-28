# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.fsdp._common_utils._named_parameters_with_duplicates 的功能正确性
API 名称：torch.distributed.fsdp._common_utils._named_parameters_with_duplicates
API 签名：_named_parameters_with_duplicates(module: nn.Module, **kwargs) -> list[tuple[str, nn.Parameter]]

实现语义（与源码一致）：
- 禁止在 kwargs 中传入 remove_duplicate；内部固定为 remove_duplicate=False 后调用 module.named_parameters(**kwargs)
- 若因此触发 AssertionError，则去掉 remove_duplicate 再调用一次

覆盖维度表：
| 覆盖维度         | 说明                                                         | 覆盖情况                                       |
|------------------|--------------------------------------------------------------|------------------------------------------------|
| 空/非空          | 无参数模块返回空 list；有参数非空                            | 已覆盖                                         |
| 枚举选项         | N/A                                                           | N/A                                            |
| 参数类型         | nn.Module；kwargs 透传 named_parameters 支持的键             | 已覆盖：prefix、recurse                        |
| 传参与不传参     | 仅 module；module + prefix；module + recurse                 | 已覆盖                                         |
| 等价类/边界值    | 共享 Parameter 多路径出现；与 remove_duplicate=False 对齐     | 已覆盖                                         |
| 正常传参场景     | 返回 list[tuple[str, Parameter]] 且与官方遍历语义一致           | 已覆盖：Linear、Sequential、共享权重           |
| 异常传参场景     | kwargs 含 remove_duplicate 触发 assert；非 Module AttributeError | 已覆盖                                  |

未覆盖项及原因：
- 源码中「去掉 remove_duplicate 重试」分支依赖自定义 Module 在断言失败时的行为，未构造专用 Mock

注意：本测试仅验证功能正确性，
     不做数值正确性校验。
"""

import pytest

import torch
import torch.nn as nn
from torch.distributed.fsdp._common_utils import _named_parameters_with_duplicates


def _expect_same_as_named_params(module: nn.Module, **extra_kw):
    """与 module.named_parameters(remove_duplicate=False, **extra_kw) 结果一致（extra_kw 不含 remove_duplicate）"""
    expected = list(module.named_parameters(remove_duplicate=False, **extra_kw))
    got = _named_parameters_with_duplicates(module, **extra_kw)
    assert got == expected
    assert isinstance(got, list)
    for name, p in got:
        assert isinstance(name, str)
        assert isinstance(p, nn.Parameter)
    return got


def test_named_parameters_with_duplicates_linear_matches_named_parameters():
    """Linear：与 named_parameters(remove_duplicate=False) 完全一致"""
    module = nn.Linear(4, 4)
    _expect_same_as_named_params(module)


def test_named_parameters_with_duplicates_sequential_matches_named_parameters():
    """Sequential：嵌套子模块命名与顺序一致"""
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
    _expect_same_as_named_params(model)


def test_named_parameters_with_duplicates_shared_weight_keeps_multiple_entries():
    """共享同一 Parameter 对象时，remove_duplicate=False 下多处 FQN 均出现"""
    class ShareWeights(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(4, 4)
            self.l2 = nn.Linear(4, 4)
            self.l2.weight = self.l1.weight
            self.l2.bias = self.l1.bias

    m = ShareWeights()
    got = _named_parameters_with_duplicates(m)
    expected = list(m.named_parameters(remove_duplicate=False))
    assert got == expected
    by_name = dict(got)
    assert by_name["l1.weight"] is by_name["l2.weight"]
    assert by_name["l1.bias"] is by_name["l2.bias"]


def test_named_parameters_with_duplicates_prefix():
    """prefix 透传：与 named_parameters(prefix=..., remove_duplicate=False) 一致"""
    module = nn.Linear(3, 3)
    _expect_same_as_named_params(module, prefix="root.")


def test_named_parameters_with_duplicates_recurse_false():
    """recurse=False：仅当前模块直接参数"""
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    _expect_same_as_named_params(model, recurse=False)


def test_named_parameters_with_duplicates_empty_module():
    """无参数模块返回空列表"""
    class Empty(nn.Module):
        pass

    m = Empty()
    assert _named_parameters_with_duplicates(m) == []


def test_named_parameters_with_duplicates_rejects_remove_duplicate_kwarg():
    """禁止传入 remove_duplicate（源码 assert）"""
    m = nn.Linear(2, 2)
    with pytest.raises(AssertionError):
        _named_parameters_with_duplicates(m, remove_duplicate=True)
    with pytest.raises(AssertionError):
        _named_parameters_with_duplicates(m, remove_duplicate=False)


def test_named_parameters_with_duplicates_non_module_raises():
    """非 Module：无 named_parameters，应 AttributeError"""
    with pytest.raises(AttributeError):
        _named_parameters_with_duplicates(object())  # type: ignore[arg-type]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

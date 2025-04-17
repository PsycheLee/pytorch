# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor
import pytest
from testutils import OperatorType, TestUtils


class TestAttnCp(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    # optimized function, auto timeout after __TIME_LIMIT seconds
    # @torch.compile(options={"aggressive_fusion": False})
    shape = (8, 8, 256, 128)
    dim = -1
    def foo(self, a, b, c):
        y = a + b
        y = y.sum(self.dim)
        y = y.unsqueeze(self.dim)
        y = y.broadcast_to(self.shape) + b
        y = c + y.permute(0, 1, 3, 2)
        return y

    # 在连续测试场景下,测试结果不稳定,建议单独重测批量测试未通过的 case
    # 若需测试更多数据类型，将dtype后面的list改成 ProtoTestCase._test_dtypes即可
    # 对indexing开关情况的测试需要用外部参数--npu_indexing=True/False完成

    def test_pointwise_cases(self):
        a, b = [torch.randn(self.shape, dtype=torch.float32, device="npu") for _ in range(2)]
        d = torch.randn(self.shape, dtype=torch.float32, device="npu")
        c = d.permute(0, 1, 3, 2).contiguous()
        func = torch.compile(self.foo, backend="inductor")
        r = func(a, b, c)
        r1 = self.foo(a, b, c)
        torch.testing.assert_close(r, r1, rtol=1e-3, atol=1e-3)

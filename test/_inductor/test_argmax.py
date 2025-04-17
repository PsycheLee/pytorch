# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor
import pytest
from testutils import OperatorType, TestUtils


class TestArgmax(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    # 在连续测试场景下,测试结果不稳定,建议单独重测批量测试未通过的 case
    # 若需测试更多数据类型，将dtype后面的list改成 ProtoTestCase._test_dtypes即可
    # 对indexing开关情况的测试需要用外部参数--npu_indexing=True/False完成
    def argmax(self, a, dim):
        return torch.argmax(a, dim)
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.skip(reason='not support yet')
    def test_argmax(self):
        shape=(512, 64)
        dim = -1
        print(f"start to test argmax on shape:{shape} dim:{dim} ")
        a = torch.randn(shape, requires_grad=False, dtype=torch.float32, device='npu')

        argmax_triton = torch.compile(self.argmax, backend="inductor", dynamic=False)
        r = self.argmax(a, dim)
        r1 = argmax_triton(a, dim)
        torch.testing.assert_close(r, r1, rtol=1e-3, atol=1e-3)



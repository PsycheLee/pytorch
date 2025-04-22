# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils


class TestArrange(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    # optimized function, auto timeout after __TIME_LIMIT seconds

    # @torch.compile(options={"aggressive_fusion": False})

    def op_calc(self, start, end, step):
        a = torch.arange(start, end, step, device=torch.device('npu'))
        y = a + a
        return y

    # 在连续测试场景下,测试结果不稳定,建议单独重测批量测试未通过的 case
    # 若需测试更多数据类型，将dtype后面的list改成 ProtoTestCase._test_dtypes即可
    # 对indexing开关情况的测试需要用外部参数--npu_indexing=True/False完成

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(2, )])
    @pytest.mark.parametrize('dtype', TestUtils._test_dtypes)
    def test_pointwise_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        s = self._generate_tensor(shape, dtype)
        start = min(s)
        end = max(s)
        step = (end - start) / 32

        std_arrange = self.op_calc(start, end, step)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_arrange = compiled_op_calc(start, end, step)

        torch.testing.assert_close(std_arrange, inductor_arrange)

    # should be implemented when __OPTYPE is OperatorType.REDUCTION
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape,dim', TestUtils._reduction_extest_SDbinding)
    @pytest.mark.parametrize('dtype', TestUtils._test_dtypes)
    @pytest.mark.skipif(__OPTYPE != OperatorType.REDUCTION, reason='not reduction operator')
    def test_reduction_cases(self, shape, dim, dtype, clear_cache):
        pass

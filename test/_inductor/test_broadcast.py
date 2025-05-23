# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu

import torch_npu._inductor

import copy
import pytest
from testutils import OperatorType, TestUtils

class TestBroadcast(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    # optimized function, auto timeout after __TIME_LIMIT seconds

    # @torch.compile(options={"aggressive_fusion": False})
    broadcast_size = 128

    def op_calc(self, a, b, dim, new_shape):
        a = a.unsqueeze(dim)
        a = a.broadcast_to(new_shape)
        b = b.unsqueeze(dim)
        b = b.broadcast_to(new_shape)
        y = a + b
        return y

    # 在连续测试场景下,测试结果不稳定,建议单独重测批量测试未通过的 case
    # 若需测试更多数据类型，将dtype后面的list改成 ProtoTestCase._test_dtypes即可
    # 对indexing开关情况的测试需要用外部参数--npu_indexing=True/False完成

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 8, 256)])
    @pytest.mark.parametrize('dtype', ['float32', 'int32', 'float16', 'bfloat16'])
    def test_view_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        a = self._generate_tensor(shape, dtype)
        b = self._generate_tensor(shape, dtype)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        for dim in [3, 2, 1, 0]:
            new_shape = list(copy.deepcopy(shape))
            new_shape.insert(dim, self.broadcast_size)
            std_broadcast = self.op_calc(a, b, dim, new_shape)
            inductor_broadcast = compiled_op_calc(a, b, dim, new_shape)

            torch.testing.assert_close(std_broadcast.float(), inductor_broadcast.float(), rtol=1e-3, atol=1e-3)
        print(f"data validation passed")

    # should be implemented when __OPTYPE is OperatorType.REDUCTION
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape,dim', TestUtils._reduction_extest_SDbinding)
    @pytest.mark.parametrize('dtype', TestUtils._test_dtypes)
    @pytest.mark.skipif(__OPTYPE != OperatorType.REDUCTION, reason='not reduction operator')
    def test_reduction_cases(self, shape, dim, dtype, clear_cache):
        pass

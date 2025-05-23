# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils


class TestAdd(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    # optimized function, auto timeout after __TIME_LIMIT seconds

    # @torch.compile(options={"aggressive_fusion": False})

    def op_calc(self, first_element, second_element):
        result = first_element + second_element
        return result

    # 在连续测试场景下,测试结果不稳定,建议单独重测批量测试未通过的 case
    # 若需测试更多数据类型，将dtype后面的list改成 ProtoTestCase._test_dtypes即可
    # 对indexing开关情况的测试需要用外部参数--npu_indexing=True/False完成

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', TestUtils._pointwise_demo_shapes)
    @pytest.mark.parametrize('dtype', ['float32', 'int64'])
    def test_pointwise_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        first_element = self._generate_tensor(shape, dtype)
        second_element = self._generate_tensor(shape, dtype)

        std_sum = self.op_calc(first_element, second_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_sum = compiled_op_calc(first_element, second_element)

        torch.testing.assert_close(std_sum, inductor_sum)

    # should be implemented when __OPTYPE is OperatorType.REDUCTION
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape,dim', TestUtils._reduction_extest_SDbinding)
    @pytest.mark.parametrize('dtype', TestUtils._test_dtypes)
    @pytest.mark.skipif(__OPTYPE != OperatorType.REDUCTION, reason='not reduction operator')
    def test_reduction_cases(self, shape, dim, dtype, clear_cache):
        pass

if __name__ == "__main__":
    size = (1024, 1024)
    test = TestAdd()
    test.test_pointwise_cases(size, 'float32',  None)
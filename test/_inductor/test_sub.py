# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from .testutils import OperatorType, TestUtils


class TestSub(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    # optimized function, auto timeout after __TIME_LIMIT seconds

    # @torch.compile(options={"aggressive_fusion": False})

    def op_calc(self, first_element, second_element):
        result = first_element - second_element
        return result

    # 在连续测试场景下,测试结果不稳定,建议单独重测批量测试未通过的 case
    # 若需测试更多数据类型，将dtype后面的list改成 ProtoTestCase._test_dtypes即可
    # 对indexing开关情况的测试需要用外部参数--npu_indexing=True/False完成

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', TestUtils._pointwise_demo_shapes)
    @pytest.mark.parametrize('dtype', ['float16', 'float32', 'bfloat16', 'int32', 'int64'])
    def test_pointwise_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        first_element = self._generate_tensor(shape, dtype)
        second_element = self._generate_tensor(shape, dtype)

        std_sub = self.op_calc(first_element, second_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_sum = compiled_op_calc(first_element, second_element)
        # print(std_sub[0:8])
        # print(inductor_sum[0:8])
        torch.testing.assert_close(std_sub, inductor_sum)

# -*- coding: utf-8 -*-
# Copyright (c) Huawei TechNologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor
import pytest
from testutils import OperatorType, TestUtils


class TestGe(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    def op_calc(self, first_element, second_element):
        return torch.ge(first_element, second_element)

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', TestUtils._pointwise_demo_shapes)
    @pytest.mark.parametrize('dtype', ['float16', 'float32', 'bfloat16', 'int32'])
    def test_pointwise_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        first_element = self._generate_tensor(shape, dtype)
        second_element = self._generate_tensor(shape, dtype)

        std_result = self.op_calc(first_element, second_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(first_element, second_element)

        torch.testing.assert_close(std_result, inductor_result)




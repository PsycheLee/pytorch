# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils


class TestRsqrt(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    def op_calc(self, first_element, second_element):
        tensor_list = [first_element, second_element]

        add_list =[first_element, second_element]
        result = torch._foreach_add_(tensor_list, add_list)
        return result

    @pytest.mark.skip(reason='compile error, torch npu segmet fault')
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', TestUtils._pointwise_demo_shapes)
    @pytest.mark.parametrize('dtype', ['int32'])
    def test_pointwise_cases(self, shape, dtype):
        torch_npu._inductor.config.enable_npu_indexing = True
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        first_element = self._generate_tensor(shape, dtype)
        second_element = self._generate_tensor(shape, dtype)

        std_result = self.op_calc(first_element, second_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(first_element, second_element)

        torch.testing.assert_close(std_result, inductor_result, rtol=1e-1, atol=1e-1)


if __name__ == "__main__":
    size = (1024, 32)
    test = TestRsqrt()
    test.test_pointwise_cases(size, 'float32')




# -*- coding: utf-8 -*-
# Copyright (c) Huawei TechNologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor
import pytest
from testutils import OperatorType, TestUtils


class TestEq(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    def op_calc(self, first_element, second_element):
        return torch.eq(first_element, second_element)

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', TestUtils._pointwise_demo_shapes)
    @pytest.mark.parametrize('dtype', ['float32', 'int32', 'float16', 'bfloat16'])
    def test_pointwise_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        first_element = self._generate_tensor(shape, dtype)
        second_element = first_element.clone()

        # randomly change some elements in second tensor
        flat_second_view = second_element.flatten()
        num_elements_to_change = first_element.numel() //3
        random_indices = torch.randint(0, first_element.numel(), (num_elements_to_change,))
        flat_second_view[random_indices] = 1- flat_second_view[random_indices]

        std_result = self.op_calc(first_element, second_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(first_element, second_element)

        torch.testing.assert_close(std_result, inductor_result)




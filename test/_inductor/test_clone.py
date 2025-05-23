# -*- coding: utf-8 -*-
# Copyright (c) Huawei TechNologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestClone(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self, input_element, dim):
        return torch.clone(input_element)

    # case： change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 64, 128)])
    @pytest.mark.parametrize('dim', [0])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        input_element = self._generate_tensor(shape, dtype)
        std_ret = self.op_calc(input_element, dim)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_ret = compiled_op_calc(input_element, dim)

        assert torch.allclose(std_ret, inductor_ret, equal_nan=True)


if __name__ == "__main__":
    size = (8, 64, 128)
    test = TestClone()
    test.test_reduction_cases_shapes(size, 2, 'float32', None)




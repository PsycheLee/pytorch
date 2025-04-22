# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestVar(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self, input_element, dim):
        return torch.var(input_element, dim)

    # case：change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 64, 128)])
    @pytest.mark.parametrize('dim', [0, 1, 2])
    @pytest.mark.parametrize('dtype', ['float16'])
    def test_reduction_cases_shapes(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        input_element = self._generate_tensor(shape, dtype)
        std_ret = self.op_calc(input_element, dim)
        # print(f"std_ret= {std_ret}")
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_ret = compiled_op_calc(input_element, dim)
        # print(f"inductor_ret= {inductor_ret}")
        rtol = 1e-1
        atol = 1e-1
        assert torch.allclose(std_ret, inductor_ret, equal_nan=True, rtol=rtol, atol=atol)


if __name__ == "__main__":
    size = (8, 64, 128)
    test = TestVar()
    test.test_reduction_cases_shapes(size, 2, 'float32', None)
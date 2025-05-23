# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestVarMean(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self, input_element, dim):
        return torch.var_mean(input_element, dim)

    # case：The shape must not be too large
    #@pytest.mark.skip(reason="npu compiler bug")
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 64, 128)])
    @pytest.mark.parametrize('dim', [0, 1, 2, (0, 2), (0, 1)])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        input_element = self._generate_tensor(shape, dtype)

        std_var, std_mean = self.op_calc(input_element, dim)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_var, inductor_mean = compiled_op_calc(input_element, dim)

        rtol = 1e-1
        atol = 1e-1
        assert torch.allclose(std_var, inductor_var, equal_nan=True, rtol=rtol, atol=atol)
        assert torch.allclose(std_mean, inductor_mean, equal_nan=True, rtol=rtol, atol=atol)


if __name__ == "__main__":
    size = (8, 64, 1024)
    test = TestVarMean()
    test.test_reduction_cases_shapes(size, 2, 'float32', None)
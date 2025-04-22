# -*- coding: utf-8 -*-
# Copyright (c) Huawei TechNologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestEmpty(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self):
        x = torch.empty(8, 64, 128, dtype=torch.float32).npu()
        x.uniform_(-100, 100)
        return x
    def op_calc_empty_permuted(self):
        input_shape = (8, 64, 128)
        physical_layout =(0, 1, 2)  #物理布局与输入形状相同
        x = torch.empty_permuted(input_shape, physical_layout).npu()
        x.uniform_(-100, 100)
        return x

    # case： change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 64, 128)])
    @pytest.mark.parametrize('dim', [0])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_cases_empty(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        std_ret = self.op_calc()
        # print(f"std_ret= {std_ret}")
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_ret = compiled_op_calc()
        # print(f"inductor_ret= {inductor_ret}")

        assert inductor_ret.numel() > 0

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 64, 128)])
    @pytest.mark.parametrize('dim', [0])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_cases_empty_permuted(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        std_ret = self.op_calc_empty_permuted()
        # print(f"std_ret= {std_ret}")
        compiled_op_calc = torch.compile(self.op_calc_empty_permuted, backend="inductor")
        inductor_ret = compiled_op_calc()
        # print(f"inductor_ret= {inductor_ret}")

        assert inductor_ret.numel() > 0


if __name__ == "__main__":
    size = (8, 64, 128)
    test = TestEmpty()
    test.test_reduction_cases_shapes(size, 2, 'float32', None)




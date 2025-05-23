# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestSumAdd(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.REDUCTION

    def foo(self,a, b, dim):
        y = a + b
        y = y.sum(dim)
        return y

    # case：change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(9, 9, 31, 64)])
    @pytest.mark.parametrize('dim', [3])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        a, b = [torch.randn(shape, requires_grad=False, dtype=torch.float32, device="npu") for _ in range(2)]
        r1 = self.foo(a, b, dim)
        func = torch.compile(self.foo, backend="inductor", dynamic=False)
        r = func(a, b, dim)
        torch.testing.assert_close(r, r1, rtol=1e-3, atol=1e-3)

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(9, 10, 31, 63)])
    @pytest.mark.parametrize('dim', [0, 1])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes1(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        a, b = [torch.randn(shape, requires_grad=False, dtype=torch.float32, device="npu") for _ in range(2)]
        r1 = self.foo(a, b, dim)
        func = torch.compile(self.foo, backend="inductor", dynamic=False)
        r = func(a, b, dim)
        torch.testing.assert_close(r, r1, rtol=1e-3, atol=1e-3)

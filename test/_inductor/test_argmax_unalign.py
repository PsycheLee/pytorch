# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import sys
sys.path.append("../..")
import torch_npu._inductor

import pytest
# from .testutils import OperatorType, TestUtils
torch_npu._inductor.config.enable_npu_indexing = True
class TestMaxWithIndex():
    __TIME_LIMIT = 100
    def op_calc(self, input_element, dim):
        return torch.argmax(input_element, dim)

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(512, 64)]) # (513, 64), (514,33)
    @pytest.mark.parametrize('dim', [-1 ])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases(self, shape, dim, dtype):
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        input_element = torch.randn(size=shape, dtype=eval('torch.' + dtype), device=torch.device("npu")) * 2000
        std_argmax = self.op_calc(input_element, dim)
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_argmax = compiled_op_calc(input_element, dim)
        torch.testing.assert_close(std_argmax, inductor_argmax, rtol=1e-2, atol=1e-2)
if __name__ == '__main__':
    self = TestMaxWithIndex()
    self.test_reduction_cases((513, 64), -1, 'float32')
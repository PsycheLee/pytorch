# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils


class TestSplitLoop(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self, a, b):
        return torch.nn.functional.gelu(a + b)

    # case：change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8,86,1152),(61,89,157),(7,89,971)])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_split_loop(self, shape, dtype):
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        a = self._generate_tensor(shape, dtype)
        b = self._generate_tensor((shape[0],1,shape[2]), dtype)
        
        std_ = self.op_calc(a, b)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_ = compiled_op_calc(a, b)
        # print(f"inductor_cat.shape= {inductor_cat.shape}")
        torch.testing.assert_close(std_,inductor_,atol=1e-3,rtol=1e-3)


if __name__ == "__main__":
    size = (8,86,1152)
    test = TestSplitLoop()
    test.test_split_loop(size, 'float32')

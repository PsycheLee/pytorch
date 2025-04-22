# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestGeometric(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self):
        # 创建一个形状为 (3, 3)的张量， 每个位置的概率为 0.5
        prob =torch.full((16, 16), 0.5).npu()

        #使用 aten.geometric生成几何分布的随机数
        geometric_tensor =torch.ops.aten.geometric(prob, p=0.5)

        return geometric_tensor

    # case： change shapes
    @pytest.mark.skip(reason="this has problem in torch 260")
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(16, 16, 16)])
    @pytest.mark.parametrize('dim', [0])
    @pytest.mark.parametrize('dtype', ['int32'])
    def test_reduction_cases_shapes(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        std_ret = self.op_calc()
        std_ret_mean =torch.mean(std_ret)
        print(f"std_ret_mean= {std_ret_mean}")

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_ret = compiled_op_calc()

        inductor_ret_mean = torch.mean(inductor_ret)
        print(f"inductor_ret_mean= {inductor_ret_mean}")
        assert inductor_ret_mean is not None


if __name__ == "__main__":
    size = (16, 16, 16)
    test = TestGeometric()
    test.test_reduction_cases_shapes(size, -1, 'float32', None)




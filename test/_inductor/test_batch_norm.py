# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestNativeBatchNorm(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self, input_element):
        # 创建权重和偏置张量
        weight = torch.ones(32).npu()
        bias = torch.zeros(32).npu()

        # 创建运行均值和方差张量
        running_mean = torch.zeros(32).npu()
        running_var = torch.ones(32).npu()


        # 执行批量归一化
        output, running_mean_out, running_var_out = torch.native_batch_norm(
            input=input_element,
            weight=weight,
            bias=bias,
            running_mean=running_mean,
            running_var=running_var,
            training=True,
            momentum=0.1,
            eps=1e-05
        )
        return output, running_mean_out, running_var_out

    @pytest.mark.skip(reason="npu compiler bug")
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(16, 32, 64)])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes(self, shape, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        input_element = self._generate_tensor(shape, dtype)

        print(f"input_element= {input_element}")
        std_ret, std_ret2, std_ret3 = self.op_calc(input_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_ret, inductor_ret2, inductor_ret3 = compiled_op_calc(input_element)
        rtol = 1e-1
        atol = 1e-1
        assert torch.allclose(std_ret, inductor_ret, equal_nan=True, rtol=rtol, atol=atol)


if __name__ == "__main__":
    size = (16, 32, 64)
    test = TestNativeBatchNorm()
    test.test_reduction_cases_shapes(size, 'float32', None)


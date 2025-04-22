# -*- coding: utf-8 -*-
# Copyright (c) Huawei TechNologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils


class TestRsqrt(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    # optimized function, auto timeout after __TIME_LIMIT seconds

    # @torch.compile(options={"aggressive_fusion": False})

    def op_calc(self, slice_4, sum_23):
        result = torch.ops.aten.embedding_dense_backward.default(sum_23, slice_4, 512, -1, False)
        return result

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(1, 512, 128)])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_pointwise_cases(self, shape, dtype):
        torch_npu._inductor.config.enable_npu_indexing = True
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        first_element = torch.randint(low=0, high=128, size=(1, 512), dtype=torch.int64).npu()
        second_element = self._generate_tensor(shape, dtype)

        std_result = self.op_calc(first_element, second_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(first_element, second_element)

        print(std_result)
        print(inductor_result)

        torch.testing.assert_close(std_result, inductor_result, rtol=1e-1, atol=1e-1)


if __name__ == "__main__":
    size = (1, 512, 128)
    test = TestRsqrt()
    test.test_pointwise_cases(size, 'float32')





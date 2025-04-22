# -*- coding: utf-8 -*-
# Copyright (c) Huawei TechNologies Co., Ltd. 2023-2023. All rights reserved.
import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestDevicePut(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self, input_element1, input_element2):
        return torch.add(input_element1, input_element2)

    # case： change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 16, 8)])
    @pytest.mark.parametrize('dtype', ['int32'])
    def test_cases_shapes(self, shape,  dtype, clear_cache):
        low = 0
        high = 2
        dtype = eval('torch.' + dtype)
        print(f"shape= {shape}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        # 指定目标设备为 NPU
        npu_device = torch.device('npu:0')
        input_element1_tmp = torch.randint(low, high, shape, dtype=dtype).cpu()
        input_element2_tmp = torch.randint(low, high, shape, dtype=dtype).cpu()
        input_element1 = torch.ops.prims.device_put(input_element1_tmp, npu_device)
        input_element2 = torch.ops.prims.device_put(input_element2_tmp, npu_device)

        std_ret = self.op_calc(input_element1, input_element2)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_ret = compiled_op_calc(input_element1, input_element2)

        assert torch.allclose(std_ret, inductor_ret, equal_nan=True)


if __name__ == "__main__":
    size = (8, 16, 8)
    test = TestDevicePut()
    test.test_cases_shapes(size, 2, 'int32', None)
        



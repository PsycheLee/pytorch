import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestRepeat(TestUtils):
    __TIME_LIMIT = 100

    def op_calc(self, input_element, dim):
        return input_element.repeat(dim)

    # case：change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(16, 128, 64)])
    @pytest.mark.parametrize('dim', [(1, 1, 2), (1, 2, 1), (2, 1, 1)]) #(2, 3, 4), (1, 2, 3)
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        input_element = self._generate_tensor(shape, dtype)

        std_ret = self.op_calc(input_element, dim)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_ret = compiled_op_calc(input_element, dim)

        torch.testing.assert_close(std_ret, inductor_ret, rtol=1e-1, atol=1e-1)


if __name__ == "__main__":
    size = (16, 512, 64)
    dim = (2, 3, 4)
    test = TestRepeat()
    test.test_reduction_cases_shapes(size, dim, 'float32', None)


import os
from testutils import TestUtils

import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
import torch_npu


class TestVarMean(TestUtils):
    def op_calc(self, input_element, dim):
        return torch.var_mean(input_element, dim)

    @parametrize('shape', [(1, 3, 5), (8, 256, 8192), (2, 5000, 5000)])
    @parametrize('dim', [0, 1, 2, (0, 2), (0, 1), (0, 1, 2)])
    @parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes(self, shape, dim, dtype):

        input_element = self._generate_tensor(shape, dtype)

        std_var, std_mean = self.op_calc(input_element, dim)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_var, inductor_mean = compiled_op_calc(input_element, dim)
        if dim == (0, 2) and shape == (8, 256, 8192):
            print(f"input_element = {input_element}, inductor_var = {inductor_var}, std_var={std_var}")
        self.assertEqual(std_var, inductor_var, atol=1e-1, rtol=1e-1, equal_nan=True)
        self.assertEqual(std_mean, inductor_mean, atol=1e-1, rtol=1e-1, equal_nan=True)


instantiate_parametrized_tests(TestVarMean)

if __name__ == "__main__":
    os.environ["ENABLE_PARALLEL_SCHEDULER"] = "false"
    run_tests()
    

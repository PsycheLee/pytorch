import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestSum(TestUtils):
    def op_calc(self, input_element, dim):
        return torch.sum(input_element, dim)

    @parametrize('shape', [(1), (8), (5000)])
    @parametrize('dim', [0])
    @parametrize('dtype', ['float32'])
    def test_1d_reduction_cases(self, shape, dim, dtype):

        input_element = self._generate_tensor(shape, dtype)
        std_sum = self.op_calc(input_element, dim)
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_sum = compiled_op_calc(input_element, dim)

        self.assertEqual(std_sum, inductor_sum, atol=1e-4, rtol=1e-4)

    @parametrize('shape', [(1, 3), (8, 8192), (5000, 5000)])
    @parametrize('dim', [0, 1, (0, 1)])
    @parametrize('dtype', ['float32'])
    def test_2d_reduction_cases(self, shape, dim, dtype):

        input_element = self._generate_tensor(shape, dtype)
        std_sum = self.op_calc(input_element, dim)
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_sum = compiled_op_calc(input_element, dim)

        self.assertEqual(std_sum, inductor_sum, atol=1e-4, rtol=1e-4)

    @parametrize('shape', [(1, 3, 5), (8, 256, 8192), (2, 5000, 5000)])
    @parametrize('dim', [0, 1, 2, (0, 2), (0, 1), (0, 1, 2)])
    @parametrize('dtype', ['float32'])
    def test_3d_reduction_cases(self, shape, dim, dtype):

        input_element = self._generate_tensor(shape, dtype)
        std_sum = self.op_calc(input_element, dim)
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_sum = compiled_op_calc(input_element, dim)

        self.assertEqual(std_sum, inductor_sum, atol=1e-4, rtol=1e-4)

instantiate_parametrized_tests(TestSum)

if __name__ == "__main__":
    run_tests()

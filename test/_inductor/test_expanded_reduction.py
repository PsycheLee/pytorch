import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestExpandedReduction(TestUtils):
    def op_calc(self, first_element, second_element):
        x = first_element * second_element
        return x.sum((0, 1))

    @parametrize('shape_x', [(2, 197, 256)])
    @parametrize('shape_y', [(2, 1, 256)])
    @parametrize('dtype', ['float16'])
    def test_expanded_reduction_cases(self, shape_x, shape_y, dtype):
        first_element = self._generate_tensor(shape_x, dtype)
        second_element = self._generate_tensor(shape_y, dtype)
        std_result = self.op_calc(first_element, second_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(first_element, second_element)
        self.assertEqual(std_result, inductor_result, atol=1e-5, rtol=1e-5)

instantiate_parametrized_tests(TestExpandedReduction)

if __name__ == "__main__":
    run_tests()

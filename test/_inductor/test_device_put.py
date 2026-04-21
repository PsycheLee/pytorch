import torch
import torch._prims as prims
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestDevicePut(TestUtils):
    def op_calc(self, input_element):
        target_device = torch.device("cpu")
        output = input_element + 1
        output = prims.device_put(output, target_device)
        output = output * 2
        return output

    @parametrize('shape', TestUtils._pointwise_demo_shapes)
    @parametrize('dtype', ['float32', 'int64'])
    def test_pointwise_cases(self, shape, dtype):
        input_element = self._generate_tensor(shape, dtype)

        std_result = self.op_calc(input_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(input_element)

        self.assertEqual(std_result.device, torch.device("cpu"))
        self.assertEqual(inductor_result.device, torch.device("cpu"))
        self.assertEqual(std_result, inductor_result)


instantiate_parametrized_tests(TestDevicePut)

if __name__ == "__main__":
    run_tests()

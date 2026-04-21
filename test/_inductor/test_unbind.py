import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestUnbind(TestUtils):
    def op_calc(self, input_element):
        output = input_element + 1
        chunks = torch.ops.aten.unbind.int(output, dim=0)
        scaled_chunks = [chunk * 2 + 1 for chunk in chunks]
        output = torch.stack(scaled_chunks, dim=0)
        return output

    @parametrize('shape', [(3, 4), (2, 8, 16)])
    @parametrize('dtype', ['float32', 'int64'])
    def test_pointwise_cases(self, shape, dtype):
        input_element = self._generate_tensor(shape, dtype)

        std_result = self.op_calc(input_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(input_element)

        self.assertEqual(std_result, inductor_result)


instantiate_parametrized_tests(TestUnbind)

if __name__ == "__main__":
    run_tests()

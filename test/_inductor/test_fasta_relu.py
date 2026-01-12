import os

import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestFastAutotuneRelu(TestUtils):
    def op_calc(self, first_element):
        result = torch.relu(first_element)
        return result

    @parametrize('shape', TestUtils._pointwise_demo_shapes)
    @parametrize('dtype', ['float16', 'float32', 'bfloat16', 'int32', 'int64'])
    def test_pointwise_cases(self, shape, dtype):
        os.environ["FASTAUTOTUNE"] = "1"
        first_element = self._generate_tensor(shape, dtype)

        std_result = self.op_calc(first_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(first_element)

        del os.environ["FASTAUTOTUNE"]
        self.assertEqual(std_result, inductor_result)

instantiate_parametrized_tests(TestFastAutotuneRelu)

if __name__ == "__main__":
    run_tests()

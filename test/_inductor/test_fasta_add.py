import os

import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestFastAutotuneAbs(TestUtils):
    def op_calc(self, first_element):
        result = torch.abs(first_element)
        return result

    @parametrize('shape', [(1024, 32), (256, 8)])
    @parametrize('dtype', ['float16', 'float32', 'bfloat16'])
    def test_pointwise_cases(self, shape, dtype):
        os.environ["FASTAUTOTUNE"] = "1"
        first_element = self._generate_tensor(shape, dtype)

        std_result = self.op_calc(first_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(first_element)
        del os.environ["FASTAUTOTUNE"]
        self.assertEqual(std_result, inductor_result, atol=1e-3, rtol=1e-3)

instantiate_parametrized_tests(TestFastAutotuneAbs)

if __name__ == "__main__":
    run_tests()
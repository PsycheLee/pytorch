import torch
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)
from testutils import TestUtils
import torch_npu._inductor


class TestFactoryReduction(TestUtils):
    def op_calc(self):
        a = torch.ones(10, device="npu")
        b = torch.ones(10, 10, device="npu")
        result = (a + b).sum(dim=-1)
        return result

    def test_factory_reduction_cases(self):   
        std_result = self.op_calc()
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc()
        self.assertEqual(std_result, inductor_result, atol=1e-1, rtol=1e-1, equal_nan=True)


instantiate_parametrized_tests(TestFactoryReduction)

if __name__ == "__main__":
    run_tests()
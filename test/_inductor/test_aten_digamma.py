import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils

class TestAtenDigamma(TestUtils):
    @parametrize('shape', [(4,3)])
    @parametrize('dtype', ['float32'])
    def test_aten_digamma_default(self, shape, dtype):
        def op_calc(first_element):
            result = torch.ops.aten.digamma.default(first_element)
            res =result +1
            return res        
        print(f"=============================================={dtype}================================")
        first_element = self._generate_tensor(shape, dtype)

        print(f"\nfirst_element\n{first_element}")
        std_sum = op_calc(first_element)

        compiled_op_calc = torch.compile(op_calc, backend="inductor")
        # import pdb;pdb.set_trace()
        inductor_sum = compiled_op_calc(first_element)
        print(f"\nstd_sum\n{std_sum}")
        print(f"\ninductor_sumn{inductor_sum}")
        self.assertEqual(std_sum, inductor_sum)

    @parametrize('shape', [(4,3)])
    @parametrize('dtype', ['float32'])
    def test_prims_digamma_default(self, shape, dtype):
        def op_calc(first_element):
            result = torch.ops.prims.digamma.default(first_element)
            res =result +1
            return res 
        print(f"=============================================={dtype}==================================")
        first_element = self._generate_tensor(shape, dtype)

        print(f"\nfirst_element\n{first_element}")
        std_sum = op_calc(first_element)

        compiled_op_calc = torch.compile(op_calc, backend="inductor")
        # import pdb;pdb.set_trace()
        inductor_sum = compiled_op_calc(first_element)
        print(f"\nstd_sum\n{std_sum}")
        print(f"\ninductor_sumn{inductor_sum}")
        self.assertEqual(std_sum, inductor_sum)

instantiate_parametrized_tests(TestAtenDigamma)

if __name__ == "__main__":
    run_tests()
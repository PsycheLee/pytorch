import torch
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)
from testutils import TestUtils
import torch_npu


class TestSqueeze(TestUtils):
    test_dtype = ['int8']

    @parametrize('shape', TestUtils._pointwise_demo_shapes)
    @parametrize('dtype', test_dtype)
    def test_squeeze_cases(self, shape, dtype):
        def op_calc(x):
            return torch.ops.aten.squeeze_.default(x)

        optimized_shape = self._ensure_shape_has_one_dim(shape)
        tensor = self._generate_tensor(optimized_shape, dtype)
        std_result = op_calc(tensor)
        compile_result = torch.compile(op_calc, backend='inductor')(tensor)
        self.assertEqual(std_result, compile_result, atol=1e-5, rtol=1e-5)

    @parametrize('shape', TestUtils._pointwise_demo_shapes)
    @parametrize('dtype', test_dtype)
    def test_squeeze_dims_cases(self, shape, dtype):
        def op_calc(x):
            return torch.ops.aten.squeeze_.dims.default(x, dim=[0])

        optimized_shape = self._ensure_shape_has_one_dim(shape)
        tensor = self._generate_tensor(optimized_shape, dtype)
        std_result = op_calc(tensor)
        compile_result = torch.compile(op_calc, backend='inductor')(tensor)
        self.assertEqual(std_result, compile_result, atol=1e-5, rtol=1e-5)


instantiate_parametrized_tests(TestSqueeze)


if __name__ == "__main__":
    run_tests()

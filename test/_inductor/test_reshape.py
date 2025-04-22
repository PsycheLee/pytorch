import torch
import torch_npu
import pytest
import torch_npu._inductor
from testutils import OperatorType, TestUtils

torch_npu._inductor.config.enable_npu_indexing = True

class TestReshape(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    B, N, S, D = (1, 12, 256, 8)

    def op_calc(self, a, b):
        a = a.reshape(self.S, self.B, self.N * self.D)
        b = b.reshape(self.S, self.B, self.N * self.D)
        y = a + b
        return y

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(1, 12, 256, 8)])
    @pytest.mark.parametrize('dtype', ['float32', 'int32', 'float16', 'bfloat16', 'int64'])
    def test_view_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        a = self._generate_tensor(shape, dtype)
        b = self._generate_tensor(shape, dtype)

        print(f"start to test reshape on shape :{shape} ")
        std_reshape = self.op_calc(a, b)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_reshape = compiled_op_calc(a, b)

        torch.testing.assert_close(std_reshape, inductor_reshape, rtol=1e-3, atol=1e-3)

        print("data validation passed")


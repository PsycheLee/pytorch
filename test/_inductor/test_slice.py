import torch
import torch_npu
import pytest
import torch_npu._inductor
from testutils import OperatorType, TestUtils


class TestSlice(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.POINTWISE

    def op_calc(self, a, b, dim, step):
        if dim == 0:
            target = a.shape[0]
            end = target // step
            a = a[:end:, ::, ::, ::]
            b = b[:end:, ::, ::, ::]
        elif dim == 1:
            target = a.shape[1]
            end = target // step
            a = a[::, :end:, ::, ::]
            b = b[::, :end:, ::, ::]
        elif dim == 2:
            target = a.shape[2]
            end = target // step
            a = a[::, ::, :end:, ::]
            b = b[::, ::, :end:, ::]
        elif dim == 3:
            target = a.shape[3]
            end = target // step
            a = a[::, ::, ::, :end:]
            b = b[::, ::, ::, :end:]
        y = a + b
        return y

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(8, 8, 256, 128)])
    @pytest.mark.parametrize('dtype', ['float32', 'int32', 'float16', 'bfloat16', 'int64'])
    def test_view_cases(self, shape, dtype, clear_cache):
        print(shape)
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))
        a = self._generate_tensor(shape, dtype)
        b = self._generate_tensor(shape, dtype)

        for dim in [3, 2, 1, 0]:
            print(f"start to test slice on dim :{dim} ")
            std_slice = self.op_calc(a, b, dim, min(shape)//2)

            compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
            inductor_slice = compiled_op_calc(a, b, dim, min(shape)//2)

            torch.testing.assert_close(std_slice, inductor_slice, rtol=1e-3, atol=1e-3)

        print("data validation passed")


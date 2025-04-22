import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils

class TestSumAdd(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.REDUCTION

    def foo(self,a, b, dim, shape):
        y = a + b
        y = y.sum(dim)
        y = y.unsqueeze(dim)
        y = y.broadcast_to(shape) + b
        return y

    # case：change shapes
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(9, 9, 31, 63)])
    @pytest.mark.parametrize('dim', [0, 1, 2])
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes1(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        a, b = [torch.randn(shape, requires_grad=False, dtype=torch.float32, device="npu") for _ in range(2)]
        r1 = self.foo(a, b, dim, shape)
        func = torch.compile(self.foo, backend="inductor", dynamic=False)
        r = func(a, b, dim, shape)
        torch.testing.assert_close(r, r1, rtol=1e-3, atol=1e-3)

import os

import torch

from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)

import torch.nn.functional as F
import torch_npu

os.environ["TORCHINDUCTOR_MAX_AUTOTUNE"] = "1"


class TestModule(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, a, b, c):
        b = torch.transpose(b, 0, 1)
        add = a + b
        sub = c - a
        add = F.gelu(add)
        mul = add * sub
        mul = mul + 3
        return mul, torch.sum(mul, dim=[0, 2], keepdim=True)


class NoInputModule(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, a):
        return torch.full(a.size, a.shape[0], device=a.device)


class TestDvmByGraphFusion(TestCase):
    @parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
    @parametrize("is_dynamic", [True, False])
    def test_basic_partitioning(self, dtype, is_dynamic):
        a = torch.normal(0, 0.01, size=(4096, 1), dtype=dtype).npu()
        b = torch.normal(0, 0.01, size=(4096, 4, 2048), dtype=torch.float16).npu()
        c = torch.normal(0, 0.01, size=(1, 2048), dtype=dtype).npu()
        model = TestModule()
        from torch_npu._inductor.dvm import graph_fusion
        from torch_npu._inductor.dvm import mlir_fusion

        dvm_compiled_model = torch.compile(
            model, backend="inductor", dynamic=is_dynamic
        )
        with torch.no_grad():
            expect = model(a, b, c)
            result = dvm_compiled_model(a, b, c)
            self.assertEqual(expect, result, atol=1e-3, rtol=1e-3)

    @parametrize("is_dynamic", [True, False])
    def test_symfloat_partitioning(self, is_dynamic):
        a = torch.normal(0, 0.01, size=(4096, 4, 2048), dtype=torch.float32).npu()
        model = NoInputModule()
        from torch_npu._inductor.dvm import graph_fusion
        from torch_npu._inductor.dvm import mlir_fusion

        dvm_compiled_model = torch.compile(
            model, backend="inductor", dynamic=is_dynamic
        )
        with torch.no_grad():
            expect = model(a)
            result = dvm_compiled_model(a)
            self.assertEqual(expect, result, atol=1e-3, rtol=1e-3)


instantiate_parametrized_tests(TestDvmByGraphFusion)

if __name__ == "__main__":
    run_tests()

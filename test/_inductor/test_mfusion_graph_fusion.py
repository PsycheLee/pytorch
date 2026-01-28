from unittest import skipIf
import torch

from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)
from torch_npu._inductor.mfusion.graph_fusion import MFusionPatch

try:
    import mfusion  # noqa: F401
    HAS_MFUSION = True
except Exception:
    HAS_MFUSION = False


class TestModule(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, a, b, c):
        b = torch.transpose(b, 0, 1)
        add = a + b
        mul = add * c
        return mul, torch.sum(mul, dim=[0, 2], keepdim=True)


@skipIf(not HAS_MFUSION, "mfusion not installed")
class TestMfusionByGraphFusion(TestCase):
    @parametrize("dtype", [torch.float16, torch.float32])
    @parametrize("is_dynamic", [True, False])
    def test_basic_partitioning(self, dtype, is_dynamic):
        a = torch.normal(0, 0.1, size=(512, 1), dtype=dtype).npu()
        b = torch.normal(0, 0.1, size=(512, 4, 1024), dtype=torch.float16).npu()
        c = torch.normal(0, 0.1, size=(1, 1024), dtype=dtype).npu()
        model = TestModule()

        with MFusionPatch():
            mfusion_compiled_model = torch.compile(
                model, backend="inductor", dynamic=is_dynamic
            )
            with torch.no_grad():
                expect = model(a, b, c)
                result = mfusion_compiled_model(a, b, c)
                self.assertEqual(expect, result, atol=1e-3, rtol=1e-3)


instantiate_parametrized_tests(TestMfusionByGraphFusion)

if __name__ == "__main__":
    run_tests()

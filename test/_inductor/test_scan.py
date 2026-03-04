import torch
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)
from testutils import TestUtils
import torch_npu


class TestScan(TestUtils):
    @staticmethod
    def _make_fn(dim: int):
        def fn(x):
            a = x + 1
            b = torch.ops.aten.cumprod(a, dim=dim)
            c = b + 1
            return c

        return fn

    @parametrize(
        "case",
        [
            # Small shapes: exercise dim=0/1/-1 axis mapping
            ((3, 4, 5), 0),
            ((3, 4, 5), 1),
            ((3, 4, 5), -1),
            # Larger scan axis: try to exercise different r-block behaviors
            ((257, 4, 5), 0),
            ((3, 257, 5), 1),
            ((3, 4, 257), -1),
            ((3, 4), 0),
            ((3, 4), -1),
        ],
    )
    def test_scan_aten_op(self, case):
        shape, dim = case
        x = torch.ones(shape, device=torch.device("npu"), dtype=torch.float32)

        fn = self._make_fn(dim)
        compiled = torch.compile(fn, backend="inductor", dynamic=False)

        out_inductor = compiled(x)
        out_eager = fn(x)

        self.assertEqual(out_eager, out_inductor, rtol=1e-4, atol=1e-4)


instantiate_parametrized_tests(TestScan)

if __name__ == "__main__":
    run_tests()

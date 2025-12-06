import torch
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
import torch_npu

class TestAssertScalar(TestUtils):
    def test_assert_scalar(self):
        def func(x):
            torch.ops.aten._assert_scalar(x.size(0) > 5, "size must be > 5")
            return x + 1

        x = torch.ones(10, device='npu')
        torch._dynamo.mark_dynamic(x, 0)
        compiled_func = torch.compile(func)
        res = compiled_func(x)
        self.assertEqual(res, x + 1)

if __name__ == "__main__":
    run_tests()

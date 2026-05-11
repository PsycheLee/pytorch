<<<<<<< HEAD
=======
from unittest import skipIf

>>>>>>> origin/v2.7.1
import torch
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
import torch_npu


<<<<<<< HEAD
=======
@skipIf(torch_npu.utils._dynamo.is_inductor_npu_initialized(), reason="Inductor npu has initialized")
>>>>>>> origin/v2.7.1
class TestLazyRegister(TestUtils):
    def test_compile_but_not_invoked(self):

        def run(x, y):
            return x + y

        run = torch.compile(run)
        self.assertFalse(torch_npu.utils._dynamo.is_inductor_npu_initialized())
    
<<<<<<< HEAD
    def test_disale_register_inductor_npu(self):
=======
    def test_disable_register_inductor_npu(self):
>>>>>>> origin/v2.7.1
        torch_npu.utils._dynamo.disable_register_inductor_npu()

        def run(x, y):
            return x - y

        run = torch.compile(run)
        x = torch.randn(10, 20).npu()
        y = torch.randn(10, 20).npu()

<<<<<<< HEAD
        with self.assertRaisesRegex(Exception, "Device npu not supported"):
=======
        with self.assertRaises(Exception):
>>>>>>> origin/v2.7.1
            _ = run(x, y)

        self.assertFalse(torch_npu.utils._dynamo.is_inductor_npu_initialized())

        torch_npu.utils._dynamo.enable_register_inductor_npu()

<<<<<<< HEAD

=======
>>>>>>> origin/v2.7.1
if __name__ == "__main__":
    run_tests()

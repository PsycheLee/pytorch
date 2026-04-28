# Supplementary test cases for torch.no_grad on NPU
#
# API: torch.no_grad() — context manager and decorator
#
# Coverage Dimension Table (only gaps not covered by upstream pytorch-2.7.1):
# +------------------------------------------+----------------------------------------------+------------------+
# | Coverage Item                            | Description                                  | Coverage Status  |
# +------------------------------------------+----------------------------------------------+------------------+
# | Parameter creation in no_grad            | Parameter.requires_grad ignores no_grad mode | Added below      |
# | Complex model inference in no_grad       | Sequential multi-layer model under no_grad   | Added below      |
# +------------------------------------------+----------------------------------------------+------------------+
#
# Already covered by pytorch-2.7.1:
#   - test/test_autograd.py::test_no_grad:
#       * Context manager: output requires_grad=False, grad_fn is None
#       * Decorator: torch.no_grad()(fn) and torch.no_grad(fn) forms
#       * Nested no_grad
#       * is_grad_enabled() returns False inside no_grad
#       * backward on no_grad output raises RuntimeError
#   - test/test_autograd.py::test_grad_mode_class_decoration:
#       * @torch.no_grad() on class/function/method
#   - test/test_autograd.py (generators/coroutines):
#       * test_set_grad_generator_functions: nested enable_grad/no_grad
#       * test_set_grad_coroutines: coroutine with grad mode switches
#   - test/test_autograd.py (in-place):
#       * test_no_grad_assignment: in-place ops under no_grad
#       * test_no_grad_modifies_version: version counter under no_grad
#   - test/test_nn.py::test_no_grad:
#       * Module (Conv2d) forward under no_grad with bfloat16/float/double
#       * backward raises RuntimeError
#   - test/test_autograd.py::test_enable_grad_decorator_no_paren:
#       * enable_grad inside no_grad
#
# Already covered by pytorch_npu (test/npu/test_locally_disabling_gradient_omputation.py):
#   - Context manager with NPU tensor
#   - Decorator with NPU tensor
#   - enable_grad inside no_grad on NPU
#   - set_grad_enabled on NPU

import torch
import torch.nn as nn
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

device = 'npu:0'
torch.npu.set_device(device)


class TestNoGradAPIGaps(TestCase):

    def test_parameter_creation_in_no_grad(self):
        """Parameter created inside no_grad should still have requires_grad=True
        (no_grad does not affect Parameter default behavior)"""
        with torch.no_grad():
            p = nn.Parameter(torch.randn(3, 5, device=device))
        self.assertTrue(p.requires_grad)

    def test_complex_model_inference_no_grad(self):
        """Multi-layer Sequential model inference under no_grad on NPU"""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.BatchNorm1d(20),
            nn.Linear(20, 5),
        ).to(device)
        x = torch.randn(4, 10, device=device, requires_grad=True)
        with torch.no_grad():
            y = model(x)
        self.assertFalse(y.requires_grad)
        self.assertIsNone(y.grad_fn)
        self.assertEqual(y.shape, (4, 5))
        self.assertEqual(y.device.type, 'npu')


if __name__ == "__main__":
    run_tests()

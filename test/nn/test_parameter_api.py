# Supplementary test cases for torch.nn.parameter.Parameter on NPU
#
# API: Parameter(data: Tensor = None, requires_grad: bool = True)
#
# Coverage Dimension Table (only gaps not covered by upstream pytorch-2.7.1):
# +------------------------------------------+----------------------------------------------+------------------+
# | Coverage Item                            | Description                                  | Coverage Status  |
# +------------------------------------------+----------------------------------------------+------------------+
# | data dtype: float16                      | Param type: half-precision tensor             | Added below      |
# | data dtype: bfloat16                     | Param type: bfloat16 tensor                  | Added below      |
# | data shape: scalar (0-dim)              | Boundary: zero-dimensional tensor            | Added below      |
# | data shape: empty (0 elements)          | Boundary: tensor with no elements            | Added below      |
# | data shape: high-dimensional (4D+)      | Boundary: high-rank tensor                   | Added below      |
# | requires_grad inside no_grad context    | Interaction: Parameter ignores no_grad mode  | Added below      |
# +------------------------------------------+----------------------------------------------+------------------+
#
# Already covered by pytorch-2.7.1:
#   - test/test_nn.py:
#       * data=None (via register_parameter tests with Parameter())
#       * Parameter in module (test_parameter_assignment, test_register_parameter_*)
#       * isinstance check (pickle tests, parameter_assignment)
#       * .data access (test_vector_to_parameters, test_non_leaf_parameters)
#   - test/test_torch.py:
#       * requires_grad=True default (test_pickle_parameter)
#       * requires_grad=False (test_pickle_parameter_no_requires_grad)
#       * deepcopy (test_deepcopy_parameter)
#       * pickle round-trip (test_pickle_parameter, test_pickle_parameter_no_requires_grad)
#   - test/test_autograd.py:
#       * Device + resize (test_parameter_resize with dtype=torch.double)
#       * Gradient computation (indirectly via nn.Linear tests)
#
# Already covered by pytorch_npu (test/nn/test_nn_api.py):
#   - Create Parameter on NPU, isinstance, requires_grad, device, shape, .data access

import torch
import torch.nn as nn
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

device = 'npu:0'
torch.npu.set_device(device)


class TestParameterAPIGaps(TestCase):

    def test_dtype_float16(self):
        """Parameter with float16 dtype should preserve dtype"""
        p = nn.Parameter(torch.randn(3, 5, dtype=torch.float16, device=device))
        self.assertEqual(p.dtype, torch.float16)
        self.assertTrue(p.requires_grad)

    def test_dtype_bfloat16(self):
        """Parameter with bfloat16 dtype should preserve dtype"""
        p = nn.Parameter(torch.randn(3, 5, dtype=torch.bfloat16, device=device))
        self.assertEqual(p.dtype, torch.bfloat16)
        self.assertTrue(p.requires_grad)

    def test_data_scalar_tensor(self):
        """Parameter from a 0-dimensional (scalar) tensor"""
        t = torch.tensor(3.14, device=device)
        p = nn.Parameter(t)
        self.assertEqual(p.dim(), 0)
        self.assertAlmostEqual(p.item(), 3.14, places=2)
        self.assertTrue(p.requires_grad)

    def test_data_empty_tensor(self):
        """Parameter from a tensor with 0 elements"""
        p = nn.Parameter(torch.empty(0, device=device))
        self.assertEqual(p.numel(), 0)
        self.assertTrue(p.requires_grad)

    def test_high_dim_tensor(self):
        """Parameter from a high-dimensional (4D) tensor"""
        p = nn.Parameter(torch.randn(2, 3, 4, 5, device=device))
        self.assertEqual(p.dim(), 4)
        self.assertEqual(p.shape, (2, 3, 4, 5))
        self.assertTrue(p.requires_grad)

    def test_requires_grad_in_no_grad_mode(self):
        """Parameter created inside no_grad context should still have requires_grad=True"""
        with torch.no_grad():
            p = nn.Parameter(torch.randn(3, 5, device=device))
        self.assertTrue(p.requires_grad)

        with torch.no_grad():
            p2 = nn.Parameter(torch.randn(3, 5, device=device), requires_grad=False)
        self.assertFalse(p2.requires_grad)


if __name__ == "__main__":
    run_tests()

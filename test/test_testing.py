import numpy as np
from torch_npu.testing.common_utils import TestCase, run_tests
from torch_npu.testing.util_test import create_common_tensor
from torch_npu.testing.common_device_type import instantiate_device_type_tests
import torch

# For testing TestCase assertEqual methods
class TestTestingEqual(TestCase):
    def test_assertTensorsSlowEqual_API(self, device):
        a = torch.tensor([[1, 1], [1, 1], [1, 1]], dtype=torch.float)
        b = torch.tensor([[2, 2], [2, 2], [2, 2]], dtype=torch.double)
        self.assertTensorsSlowEqual(a, b, prec=3)
        
    def test_assertRtolEqual_API(self, device):
        a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float)
        b = torch.tensor([[1, 2], [3, 4]], dtype=torch.float)
        self.assertRtolEqual(a, b)
        
    def test_assertEqual_API(self, device):
        a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float)
        b = torch.tensor([[1, 2], [3, 4]], dtype=torch.double)
        self.assertEqual(a, b)
        
    def test_assertAlmostEqual_API(self, device):
        a = torch.tensor(1, dtype=torch.float)
        b = torch.tensor(1.05, dtype=torch.double)
        self.assertAlmostEqual(a, b, places=1)
        
    def test_assertNotEqual_API(self, device):
        a = torch.tensor(0, dtype=torch.float)
        b = torch.tensor(1, dtype=torch.double)
        self.assertNotEqual(a, b)
  
  
instantiate_device_type_tests(TestTestingEqual, globals(), except_for="cpu")

if __name__ == "__main__":
    run_tests()

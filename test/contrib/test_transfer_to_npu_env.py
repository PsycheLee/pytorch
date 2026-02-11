import os
os.environ["TORCH_NPU_TRANSFER_TO_NPU"] = "1"

import torch
from torch_npu.testing.testcase import TestCase, run_tests


class TestTransferToNpuEnv(TestCase):
    """Test transfer_to_npu auto-import via environment variable"""

    def test_cuda_replaced_with_env(self):
        """Test that CUDA APIs are replaced with NPU interfaces when environment variable is set to 1"""
        device = torch.device("cuda:0")
        self.assertEqual(device.type, 'npu')

        tensor = torch.randn(2, 3, device="cuda")
        self.assertEqual(tensor.device.type, 'npu')

        current_device = torch.cuda.current_device()
        self.assertIsInstance(current_device, int)

        is_available = torch.cuda.is_available()
        self.assertIsInstance(is_available, bool)

        torch.cuda.set_device(0)

        stream = torch.cuda.current_stream()
        self.assertTrue(hasattr(stream, 'device'))

        stream = torch.cuda.Stream()
        self.assertTrue(hasattr(stream, 'device'))

        allocated = torch.cuda.memory_allocated()
        self.assertIsInstance(allocated, int)

        max_allocated = torch.cuda.max_memory_allocated()
        self.assertIsInstance(max_allocated, int)

        with torch.cuda.device(0):
            tensor = torch.randn(2, 3)
            self.assertEqual(tensor.device.type, 'npu')

        self.assertTrue(hasattr(torch.cuda, 'amp'))


if __name__ == "__main__":
    run_tests()

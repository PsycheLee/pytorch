import torch
import torch_npu
from torch_npu.utils.syncbatchnorm import SyncBatchNorm
from torch_npu.testing.testcase import TestCase, run_tests


class TestSyncBatchnorm(TestCase):

    def test_single_element_input_error_npu(self):
        if not torch_npu.npu.is_available():
            self.skipTest("NPU is not available")

        input_tensor = torch.randn(1, 1, 1, 1, requires_grad=True, device="npu")
        weight = torch.randn(1, device="npu")
        bias = torch.randn(1, device="npu")
        running_mean = torch.zeros(1, device="npu")
        running_var = torch.ones(1, device="npu")
        eps = 1e-5
        momentum = 0.1
        process_group = None
        world_size = 1

        with self.assertRaises(ValueError):
            SyncBatchNorm.apply(input_tensor, weight, bias, running_mean, running_var, eps, momentum, process_group,
                                world_size)


if __name__ == '__main__':
    run_tests()
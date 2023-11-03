import numpy as np
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestNPURmsNorm(TestCase):

    def supported_op_exec(self, x, gamma):
        x_fp32 = x.astype(np.float32)
        gamma_fp32 = gamma.astype(np.float32)
        variance = np.mean(np.power(x_fp32, 2), axis=-1, keepdims=True)
        epsilon = 1e-6
        std = np.sqrt(variance + epsilon)
        rstd = 1/ std
        result_mid = x_fp32 * rstd
        result = result_mid * gamma_fp32
        return result, rstd

    def custom_op_exec(self, x, gamma):
        y, rstd = torch_npu.rms_norm(x, gamma)
        return y.cpu().detach(), rstd.cpu().detach()

    def test_rms_norm(self, device="npu"):
        item_x = [np.float32, 0, [1024, 12288]]
        item_gamma = [np.float32, 0, [12288]]
        cpu_input_0, npu_input_0 = create_common_tensor(item_x, 0, 100)
        cpu_input_1, npu_input_1 = create_common_tensor(item_gamma, 0, 100)

        supported_output0, supported_output1 = self.supported_op_exec(cpu_input_0, cpu_input_1)
        custom_output0, custom_output1 = self.custom_op_exec(npu_input_0, npu_input_1)
        self.assertRtolEqual(supported_output0, custom_output0)
        self.assertRtolEqual(supported_output1, custom_output1)


if __name__ == "__main__":
    run_tests()

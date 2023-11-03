import numpy as np
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestNPURmsNormBackward(TestCase):

    def supported_op_exec(self, dy, x, rstd, gamma):
        rstd = np.expand_dims(rstd, axis = [-1])
        gamma = np.expand_dims(gamma, axis=[0])
        np.broadcast(rstd, dy)
        np.broadcast(gamma, dy)
        dgamma = np.sum(input_grad * x * rstd, 0, keepdims=True)
        dxp1 = dy * gamma * rstd
        dxp2 = x * np.sum(rstd*rstd*rstd*dy*gamma*x, 1, keepdims=True)/12288
        dx = dxp1 - dxp2
        return dx, dgamma

    def custom_op_exec(self, dy, x, rstd, gamma):
        dx, dgamma = torch_npu.rms_norm_backward(dy, x, rstd, gamma)
        return dx.cpu().detach(), dgamma.cpu().detach()

    def test_npu_rms_norm_backward(self, device="npu"):

        item_dy = [np.float32, 0, [1024, 12288]]
        item_x = [np.float32, 0, [1024, 12288]]
        item_rstd = [np.float32, 0, [1024]]
        item_gamma = [np.float32, 0, [12288]]

        cpu_input_0, npu_input_0 = create_common_tensor(item_dy, 0, 100)
        cpu_input_1, npu_input_1 = create_common_tensor(item_x, 0, 100)
        cpu_input_2, npu_input_2 = create_common_tensor(item_rstd, 0, 100)
        cpu_input_3, npu_input_3 = create_common_tensor(item_gamma, 0, 100)

        supported_output0, supported_output1 = self.supported_op_exec(cpu_input_0, cpu_input_1, cpu_input_2, cpu_input_3)
        custom_output0, custom_output1 = self.custom_op_exec(npu_input_0, npu_input_1, npu_input_2, npu_input_3)
        self.assertRtolEqual(supported_output0, custom_output0)
        self.assertRtolEqual(supported_output1, custom_output1)


if __name__ == "__main__":
    run_tests()

import numpy as np
import torch_npu
import torch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import get_npu_device


class TestNPURmsNormBackward(TestCase):

    def supported_op_exec(self, dy, x, rstd, gamma):
        rstd = np.expand_dims(rstd, axis = [-1])
        gamma = np.expand_dims(gamma, axis=[0])
        np.broadcast(rstd, dy)
        np.broadcast(gamma, dy)
        dgamma = np.sum(dy * x * rstd, 0, keepdims=True)
        dxp1 = dy * gamma * rstd
        dxp2 = x * np.sum(rstd*rstd*rstd*dy*gamma*x, 1, keepdims=True)/12288
        dx = dxp1 - dxp2
        return dx, dgamma

    def custom_op_exec(self, dy, x, rstd, gamma):
        dx, dgamma = torch_npu.npu_rms_norm_backward(dy, x, rstd, gamma)
        return dx.cpu().numpy(), dgamma.cpu().numpy()

    def test_npu_rms_norm_backward(self, device="npu"):
        if device is None:
            device = get_npu_device()

        cpu_input0 = np.random.uniform(0, 100, [1024, 12288]).astype(np.float32)
        cpu_input1 = np.random.uniform(0, 100, [1024, 12288]).astype(np.float32)
        cpu_input2 = np.random.uniform(0, 100, [1024]).astype(np.float32)
        cpu_input3 = np.random.uniform(0, 100, [12288]).astype(np.float32)

        npu_input0 = torch.from_numpy(cpu_input0).to(device)
        npu_input1 = torch.from_numpy(cpu_input1).to(device)
        npu_input2 = torch.from_numpy(cpu_input2).to(device)
        npu_input3 = torch.from_numpy(cpu_input3).to(device)

        supported_output0, supported_output1 = self.supported_op_exec(cpu_input0, cpu_input1, cpu_input2, cpu_input3)
        custom_output0, custom_output1 = self.custom_op_exec(npu_input0, npu_input1, npu_input2, npu_input3)
        self.assertRtolEqual(supported_output0, custom_output0)
        self.assertRtolEqual(supported_output1, custom_output1)


if __name__ == "__main__":
    run_tests()

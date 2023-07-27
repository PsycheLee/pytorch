import torch

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestSoftmaxCrossentropyWithLogits(TestCase):

    def npu_op_exec(self, input1, label):
        input1.requires_grad_(True)
        output = torch_npu.npu_softmax_cross_entropy_with_logits(input1, label)
        output.backward(torch.ones_like(output))
        input_grad = input1.grad
        output = output.detach().cpu()
        return input_grad, output

    def test_softmaxcross(self):
        input1 = torch.tensor([[1.,2.,3.,4.]]).npu()
        label = torch.tensor([[1.,2.,3.,4.]]).npu()
        exresult = torch.tensor([14.4019])
        input_grad, output = self.npu_op_exec(input1, label)
        self.assertIsNotNone(input_grad)
        self.assertRtolEqual(exresult, output)


if __name__ == "__main__":
    run_tests()
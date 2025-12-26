import numpy as np
import torch
from torch.distributed._tensor import distribute_tensor, Replicate, Shard
# from torch_npu.testing._internal.common_dtensor import NPUDTensorTestBase
from torch.testing._internal.common_utils import TestCase
from torch._subclasses.fake_tensor import (
    FakeTensorMode,
)
from torch.testing._internal.distributed._tensor.common_dtensor import DTensorTestBase

import torch_npu
from torch_npu.testing.testcase import run_tests
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU

class TestRegisterSharding(DTensorTestBase):
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_replicate_dim1(self):
        mesh = self.build_device_mesh()

        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
        # 入参构造
            input_tensor = torch.randn(size, device="npu", requires_grad=True)
            repeats_value = 3

            # 如果有Tensor类型的入参，转换为DTensor
            input_dtensor = distribute_tensor(input_tensor, mesh, [Replicate()])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, mesh, [Replicate()])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)


if __name__ == "__main__":
    run_tests()
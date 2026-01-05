import numpy as np
import torch
from torch.distributed._tensor import distribute_tensor, Replicate, Shard
from torch.testing._internal.common_utils import run_tests

import torch_npu
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU
from torch_npu.testing._internal.common_dtensor import NPUDTensorTestBase


class TestRegisterSharding(NPUDTensorTestBase):
    @with_comms
    def generate_data_cross_entropy_loss(self, N, C, input_strategy, target_strategy, weight_strategy=None):
        mesh = self.build_device_mesh()

        x = torch.randn(N, C, device="npu", requires_grad=True)
        target = torch.arange(0, N, device="npu")
        input_dtensor = distribute_tensor(x, mesh, input_strategy)
        target_dtensor = distribute_tensor(target, mesh, target_strategy)

        if weight_strategy:
            weight = torch.rand(C, device="npu")
            weight_dtensor = distribute_tensor(weight, mesh, weight_strategy)

            input_tuple = (x, target, weight, input_dtensor, target_dtensor, weight_dtensor)

            return input_tuple
        else:
            input_tuple = (x, target, input_dtensor, target_dtensor)
            
            return input_tuple

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_npu_npu_cross_entropy_loss_replicate(self):
        x, target, input_dtensor, target_dtensor = self.generate_data_cross_entropy_loss(8, 8, [Replicate()], [Replicate()])

        loss, log_prob, _, _ = torch_npu.npu_cross_entropy_loss(x, target, reduction="none")
        loss_dtensor, log_prob_dtensor, _, _ = torch_npu.npu_cross_entropy_loss(input_dtensor, target_dtensor, reduction="none")

        self.assertEqual(loss_dtensor.full_tensor(), loss)
        self.assertEqual(log_prob_dtensor.full_tensor(), log_prob)

    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_npu_npu_cross_entropy_loss_input_shard0_not_evenly_shardable(self):
        x, target, input_dtensor, target_dtensor = self.generate_data_cross_entropy_loss(7, 8, [Shard(0)], [Shard(0)])

        loss, log_prob, _, _ = torch_npu.npu_cross_entropy_loss(x, target, reduction="mean")
        loss_dtensor, log_prob_dtensor, _, _ = torch_npu.npu_cross_entropy_loss(input_dtensor, target_dtensor, reduction="mean")

        self.assertEqual(loss_dtensor.full_tensor(), loss)
        self.assertEqual(log_prob_dtensor.full_tensor(), log_prob)

    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_npu_npu_cross_entropy_loss_input_shard0_evenly_shardable(self):
        x, target, input_dtensor, target_dtensor = self.generate_data_cross_entropy_loss(8, 8, [Shard(0)], [Shard(0)])

        loss, log_prob, _, _ = torch_npu.npu_cross_entropy_loss(x, target, reduction="mean")
        loss_dtensor, log_prob_dtensor, _, _ = torch_npu.npu_cross_entropy_loss(input_dtensor, target_dtensor, reduction="mean")

        self.assertEqual(loss_dtensor.full_tensor(), loss)
        self.assertEqual(log_prob_dtensor.full_tensor(), log_prob)


    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_npu_npu_cross_entropy_loss_input_shard0_evenly_shardable_weight(self):
        reductions = ["none", "sum"]
        x, target, weight, input_dtensor, target_dtensor, weight_dtensor = self.generate_data_cross_entropy_loss(8, 8, [Shard(0)], [Shard(0)], [Replicate()])

        for re in reductions:
            loss, log_prob, _, _ = torch_npu.npu_cross_entropy_loss(x, target, weight, re)
            loss_dtensor, log_prob_dtensor, _, _ = torch_npu.npu_cross_entropy_loss(input_dtensor, target_dtensor, weight_dtensor, re)

            self.assertEqual(loss_dtensor.full_tensor(), loss)
            self.assertEqual(log_prob_dtensor.full_tensor(), log_prob)

    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_npu_npu_cross_entropy_loss_backward_replicate_reduction_is_mean(self):
        x, target, input_dtensor, target_dtensor = self.generate_data_cross_entropy_loss(8, 8, [Replicate()], [Replicate()])

        loss, log_prob, _, _ = torch_npu.npu_cross_entropy_loss(x, target, reduction="mean")
        loss_dtensor, log_prob_dtensor, _, _ = torch_npu.npu_cross_entropy_loss(input_dtensor, target_dtensor, reduction="mean")

        loss.backward()
        loss_dtensor.backward()
        self.assertEqual(input_dtensor.grad.full_tensor(), x.grad)

    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_npu_npu_cross_entropy_loss_backward_input_shard0_reduction_is_none(self):
        reductions = ["none", "sum", "mean"]
        x, target, input_dtensor, target_dtensor = self.generate_data_cross_entropy_loss(8, 8, [Shard(0)], [Shard(0)])
        
        for re in reductions:
            loss, log_prob, _, _ = torch_npu.npu_cross_entropy_loss(x, target, reduction=re)
            loss_dtensor, log_prob_dtensor, _, _ = torch_npu.npu_cross_entropy_loss(input_dtensor, target_dtensor, reduction=re)
            if re == "none":
                loss.backward()
                loss_dtensor.backward()
                self.assertEqual(input_dtensor.grad.full_tensor(), x.grad)
            else:
                grad = torch.randn(loss.size(), device="npu")
                grad_dtensor = distribute_tensor(grad, input_dtensor.mesh, [Shard(0)])

                loss.backward(grad)
                loss_dtensor.backward(grad_dtensor)
                self.assertEqual(input_dtensor.grad.full_tensor(), x.grad)
    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_npu_npu_cross_entropy_loss_backward_input_shard1_reduction_is_sum(self):
        x, target, input_dtensor, target_dtensor = self.generate_data_cross_entropy_loss(8, 8, [Shard(1)], [Shard(0)])

        loss, log_prob, _, _ = torch_npu.npu_cross_entropy_loss(x, target, reduction="sum")
        loss_dtensor, log_prob_dtensor, _, _ = torch_npu.npu_cross_entropy_loss(input_dtensor, target_dtensor, reduction="sum")
        
        loss.backward()
        loss_dtensor.backward()
        self.assertEqual(input_dtensor.grad.full_tensor(), x.grad)
    
    @with_comms
    def generate_data_repeat_interleave_self_int(self, size, repeats_value, input_strategy):
        mesh = self.build_device_mesh()

        input_tensor = torch.randn(size, device="npu", requires_grad=True)
        input_dtensor = distribute_tensor(input_tensor, mesh, input_strategy)

        return input_tensor, repeats_value, input_dtensor

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_replicate(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((5, 5), 3, [Replicate()])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
        output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_shard1(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((8, 8), 3, [Shard(1)])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
        output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_shard0(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((8, 8), 3, [Shard(0)])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
        output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_dim_is_None_shard0(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((5, 8), 3, [Shard(0)])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value)
        output = torch.repeat_interleave(input_tensor, repeats_value)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_dim_is_None_shard1(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((5, 8), 3, [Shard(1)])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value)
        output = torch.repeat_interleave(input_tensor, repeats_value)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_dim_is_None_shard0_is_evenly_shardable(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((8, 5), 3, [Shard(0)])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value)
        output = torch.repeat_interleave(input_tensor, repeats_value)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_shard0_dim1_is_not_evenly_shardable(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((5, 5), 3, [Shard(0)])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
        output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_self_int_shard1_dim1_is_not_evenly_shardable(self):
        input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int((5, 8), 3, [Shard(1)])

        output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
        output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)
        
        self.assertEqual(output_dtensor.full_tensor(), output)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_replicate_dim1(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Replicate()])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Replicate()])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_replicate_shard0_dim1(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Replicate()])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Shard(0)])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_shard1_replicate_dim1(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Shard(1)])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Replicate()])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_replicate_dim_None(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Replicate()])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value)
            output = torch.repeat_interleave(input_tensor, repeats_value)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Replicate()])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_shard00_dim1(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Shard(0)])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Shard(0)])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_shard01_dim1(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Shard(0)])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Shard(1)])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_shard10_dim1(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Shard(1)])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Shard(0)])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_torch_repeat_interleave_backward_self_int_shard11_dim1(self):
        sizes = [(2, 2), (5, 5), (5, 8), (8, 5), (8, 8)]

        for size in sizes:
            input_tensor, repeats_value, input_dtensor = self.generate_data_repeat_interleave_self_int(size, 3, [Shard(1)])

            output_dtensor = torch.repeat_interleave(input_dtensor, repeats_value, dim=1)
            output = torch.repeat_interleave(input_tensor, repeats_value, dim=1)

            grad_tensor = torch.randn(output.size(), device="npu")
            grad_dtensor = distribute_tensor(grad_tensor, input_dtensor.mesh, [Shard(1)])

            output_dtensor.backward(grad_dtensor)
            output.backward(grad_tensor)
            self.assertEqual(input_dtensor.grad.full_tensor(), input_tensor.grad)


if __name__ == "__main__":
    run_tests()

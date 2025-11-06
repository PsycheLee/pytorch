import torch
from torch.distributed._tensor import distribute_tensor, Replicate, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import DTensorTestBase

import torch_npu
from torch_npu.testing.testcase import run_tests
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU


class TestMathOps(DTensorTestBase):
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rms_norm_forward(self):
        device_mesh = self.build_device_mesh()

        x = torch.randn((1, 128, 64), dtype=torch.float32).npu()
        gamma = torch.randn(64, dtype=torch.float32).npu()

        y, rstd = torch_npu.npu_rms_norm(x, gamma)

        dist_x = distribute_tensor(x, device_mesh, [Shard(1)])
        dist_gamma = distribute_tensor(gamma, device_mesh, [Replicate()])

        dist_y, dist_rstd = torch_npu.npu_rms_norm(dist_x, dist_gamma)

        self.assertEqual(dist_y.full_tensor(), y)
        self.assertEqual(dist_gamma.full_tensor(), gamma)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rms_norm_backward(self):
        device_mesh = self.build_device_mesh()

        x = torch.randn((1, 128, 64), dtype=torch.float32).npu()
        gamma = torch.randn(64, dtype=torch.float32).npu()
        grad_y = torch.randn((1, 128, 64), dtype=torch.float32).npu()

        x = x.npu()
        gamma = gamma.npu()
        grad_y = grad_y.npu()
        x.requires_grad = True
        gamma.requires_grad = True

        y, rstd = torch_npu.npu_rms_norm(x, gamma, epsilon=1e-06)
        y.backward(grad_y)
        dx = x.grad
        dw = gamma.grad

        dist_x = distribute_tensor(x, device_mesh, [Shard(2)])
        dist_gamma = distribute_tensor(gamma, device_mesh, [Replicate()])

        dist_y, dist_rsts = torch_npu.npu_rms_norm(dist_x, dist_gamma, epsilon=1e-06)
        dist_grad_y = distribute_tensor(grad_y, device_mesh, dist_y.placements)
        dist_y.backward(dist_grad_y)
        dist_dx = dist_x.grad
        dist_dw = dist_gamma.grad

        self.assertEqual(dist_y.full_tensor(), y)
        self.assertEqual(dist_gamma.full_tensor(), gamma)

        self.assertEqual(dist_dx.full_tensor(), dx)
        self.assertEqual(dist_dw.full_tensor(), dw)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_bsnd(self):
        #BSND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 16, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu()
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_bsnd_shard0(self):
        #BSND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 16, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu()
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Shard(0)])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_bnsd(self):
        #BNSD
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 8, 16, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu()
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_bnsd_shard0(self):
        #BNSD
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 8, 16, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu()
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Shard(0)])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_sbnd(self):
        #SBND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((16, 14, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu()
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_sbnd_shard1(self):
        #SBND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((16, 14, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu()
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Shard(1)])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_backward_bsnd(self):
        #BSND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 16, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu()

        grad_out =  torch.randn((4, 16, 8, 32), dtype=torch.float32).npu()
        input_tensor.requires_grad = True
        cos_tensor.requires_grad = True
        sin_tensor.requires_grad = True
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        dist_grad_out = distribute_tensor(grad_out, device_mesh, dist_out.placements)
        dist_out.backward(dist_grad_out)

        dist_dinput = dist_input.grad
        dist_dcos = dist_cos.grad
        dist_dsin = dist_sin.grad

        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
        self.assertEqual(dist_dinput.full_tensor(), dinput)
        self.assertEqual(dist_dcos.full_tensor(), dcos)
        self.assertEqual(dist_dsin.full_tensor(), dsin)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_backward_bsnd_shard0(self):
        #BSND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 16, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 16, 1, 32), dtype=torch.float32).npu()

        grad_out =  torch.randn((4, 16, 8, 32), dtype=torch.float32).npu()
        input_tensor.requires_grad = True
        cos_tensor.requires_grad = True
        sin_tensor.requires_grad = True
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Shard(0)])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        dist_grad_out = distribute_tensor(grad_out, device_mesh, dist_out.placements)
        dist_out.backward(dist_grad_out)

        dist_dinput = dist_input.grad
        dist_dcos = dist_cos.grad
        dist_dsin = dist_sin.grad

        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
        self.assertEqual(dist_dinput.full_tensor(), dinput)
        self.assertEqual(dist_dcos.full_tensor(), dcos)
        self.assertEqual(dist_dsin.full_tensor(), dsin)


    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_backward_bnsd(self):
        #BNSD
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 8, 16, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu()
        grad_out =  torch.randn((4, 8, 16, 32), dtype=torch.float32).npu()
        input_tensor.requires_grad = True
        cos_tensor.requires_grad = True
        sin_tensor.requires_grad = True
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        dist_grad_out = distribute_tensor(grad_out, device_mesh, dist_out.placements)
        dist_out.backward(dist_grad_out)

        dist_dinput = dist_input.grad
        dist_dcos = dist_cos.grad
        dist_dsin = dist_sin.grad

        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
        self.assertEqual(dist_dinput.full_tensor(), dinput)
        self.assertEqual(dist_dcos.full_tensor(), dcos)
        self.assertEqual(dist_dsin.full_tensor(), dsin)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_backward_bnsd_shard0(self):
        #BNSD
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((4, 8, 16, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((1, 1, 16, 32), dtype=torch.float32).npu()
        grad_out =  torch.randn((4, 8, 16, 32), dtype=torch.float32).npu()
        input_tensor.requires_grad = True
        cos_tensor.requires_grad = True
        sin_tensor.requires_grad = True
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Shard(0)])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        dist_grad_out = distribute_tensor(grad_out, device_mesh, dist_out.placements)
        dist_out.backward(dist_grad_out)

        dist_dinput = dist_input.grad
        dist_dcos = dist_cos.grad
        dist_dsin = dist_sin.grad

        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
        self.assertEqual(dist_dinput.full_tensor(), dinput)
        self.assertEqual(dist_dcos.full_tensor(), dcos)
        self.assertEqual(dist_dsin.full_tensor(), dsin)        

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_backward_sbnd(self):
        #SBND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((16, 4, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu()
        grad_out =  torch.randn((16, 4, 8, 32), dtype=torch.float32).npu()
        input_tensor.requires_grad = True
        cos_tensor.requires_grad = True
        sin_tensor.requires_grad = True
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        dist_grad_out = distribute_tensor(grad_out, device_mesh, dist_out.placements)
        dist_out.backward(dist_grad_out)
        dist_dinput = dist_input.grad
        dist_dcos = dist_cos.grad
        dist_dsin = dist_sin.grad
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
        self.assertEqual(dist_dinput.full_tensor(), dinput)
        self.assertEqual(dist_dcos.full_tensor(), dcos)
        self.assertEqual(dist_dsin.full_tensor(), dsin)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_backward_sbnd_shard1(self):
        #SBND
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn((16, 4, 8, 32), dtype=torch.float32).npu()
        cos_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu() 
        sin_tensor = torch.randn((16, 1, 1, 32), dtype=torch.float32).npu()
        grad_out =  torch.randn((16, 4, 8, 32), dtype=torch.float32).npu()
        input_tensor.requires_grad = True
        cos_tensor.requires_grad = True
        sin_tensor.requires_grad = True
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Shard(1)])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin =  distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        dist_grad_out = distribute_tensor(grad_out, device_mesh, dist_out.placements)
        dist_out.backward(dist_grad_out)
        dist_dinput = dist_input.grad
        dist_dcos = dist_cos.grad
        dist_dsin = dist_sin.grad
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
        self.assertEqual(dist_dinput.full_tensor(), dinput)
        self.assertEqual(dist_dcos.full_tensor(), dcos)
        self.assertEqual(dist_dsin.full_tensor(), dsin)

if __name__ == "__main__":
    run_tests()

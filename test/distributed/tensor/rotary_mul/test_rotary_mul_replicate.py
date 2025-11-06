import torch
from torch.distributed._tensor import distribute_tensor, Replicate
from torch_npu.testing._internal.common_dtensor import NPUDTensorTestBase

import torch_npu
from torch_npu.testing.testcase import run_tests
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU

from .test_rotary_mul_common import RotaryPositionEmbeddingDTensor

def get_shape(B, S, N, D, input_layout="SBND", cos_layout="SBND"):
    if input_layout == "SBND":
        input_shape = [S, B, N, D]
        if cos_layout == "S11D":
            cos_shape = [S, 1, 1, D]
        elif cos_layout == "SB1D":
            cos_shape = [S, B, 1, D]
        elif cos_layout == "SBND":
            cos_shape = [S, B, N, D]
        else:
            raise ValueError(f"不支持的输入布局格式: {cos_layout}. 支持的格式: 'S11D', 'SB1D', 'SBND'")
    elif input_layout == "BSND":
        input_shape = [B, S, N, D]
        if cos_layout == "1S1D":
            cos_shape = [1, S, 1, D]
        elif cos_layout == "BS1D":
            cos_shape = [B, S, 1, D]
        elif cos_layout == "BSND":
            cos_shape = [B, S, N, D]
        else:
            raise ValueError(f"不支持的输入布局格式: {cos_layout}. 支持的格式: '1S1D', 'BS1D', 'BSND'")
    elif input_layout == "BNSD":
        input_shape = [B, N, S, D]
        if cos_layout == "11SD":
            cos_shape = [1, 1, S, D]
        elif cos_layout == "B1SD":
            cos_shape = [B, 1, S, D]
        elif cos_layout == "BNSD":
            cos_shape = [B, N, S, D]
        else:
            raise ValueError(f"不支持的输入布局格式: {cos_layout}. 支持的格式: '11SD', 'B1SD', 'BNSD'")
    else:
        raise ValueError(f"不支持的输入布局格式: {input_layout}. 支持的格式: 'SBND', 'BSND', 'BNSD'")
    return input_shape, cos_shape

def generate_data_forward(B, S, N, D, input_layout="SBND", cos_layout="SBND"):
    input_shape, cos_shape = get_shape(B, S, N, D, input_layout, cos_layout)
    input_tensor = torch.randn(input_shape, dtype=torch.float16).npu()
    cos_tensor = (torch.rand(cos_shape, dtype=torch.float16) * 2 - 1).npu()
    sin_tensor = (torch.rand(cos_shape, dtype=torch.float16) * 2 - 1).npu()
    return input_tensor, cos_tensor, sin_tensor

def generate_data_backward(B, S, N, D, input_layout="SBND", cos_layout="SBND"):
    input_shape, _ =get_shape(B, S, N, D, input_layout, cos_layout)
    input_tensor, cos_tensor, sin_tensor  = generate_data_forward(B, S, N, D, input_layout, cos_layout)
    grad_out = torch.randn(input_shape, dtype=torch.float16).npu()
    input_tensor.requires_grad = True
    cos_tensor.requires_grad = True
    sin_tensor.requires_grad = True
    return input_tensor, cos_tensor, sin_tensor, grad_out

class TestRotaryMulReplicateOps(NPUDTensorTestBase):
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_bsnd_cos_1s1d_replicate(self):
        """
        BSND场景下,前向计算过程中全部replicate的基础测试场景
        input: [B, S, N, D]
        cos/sin: [1, S, 1, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="BSND", cos_layout="1S1D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_bsnd_cos_bs1d_replicate(self):
        """
        BSND场景下,前向计算过程中全部replicate的基础测试场景
        input: [B, S, N, D]
        cos/sin: [B, S, 1, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="BSND", cos_layout="BS1D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_bsnd_cos_bsnd_replicate(self):
        """
        BSND场景下,前向计算过程中全部replicate的基础测试场景
        input: [B, S, N, D]
        cos/sin: [B, S, N, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="BSND", cos_layout="BSND")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_bnsd_cos_11sd_replicate(self):
        """
        BNSD场景下,前向计算过程中全部replicate的基础测试场景
        input: [B, N, S, D]
        cos/sin: [1, 1, S, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="BNSD", cos_layout="11SD")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_bnsd_cos_b1sd_replicate(self):
        """
        BNSD场景下,前向计算过程中全部replicate的基础测试场景
        input: [B, N, S, D]
        cos/sin: [B, 1, S, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="BNSD", cos_layout="B1SD")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_bnsd_cos_bnsd_replicate(self):
        """
        BNSD场景下,前向计算过程中全部replicate的基础测试场景
        input: [B, N, S, D]
        cos/sin: [B, N, S, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="BNSD", cos_layout="BNSD")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_sbnd_cos_s11d_replicate(self):
        """
        SBND场景下,前向计算过程中全部replicate的基础测试场景
        input: [S, B, N, D]
        cos/sin: [S, 1, 1, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="SBND", cos_layout="S11D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_sbnd_cos_sb1d_replicate(self):
        """
        SBND场景下,前向计算过程中全部replicate的基础测试场景
        input: [S, B, N, D]
        cos/sin: [S, B, 1, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="SBND", cos_layout="SB1D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)
    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_forward_x_sbnd_cos_sbnd_replicate(self):
        """
        SBND场景下,前向计算过程中全部replicate的基础测试场景
        input: [S, B, N, D]
        cos/sin: [S, B, N, D]
        """
        B = 16
        S = 64
        N = 16
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor = generate_data_forward(B, S, N, D, input_layout="SBND", cos_layout="SBND")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
        dist_out = torch_npu.npu_rotary_mul(dist_input, dist_cos, dist_sin)
        self.assertEqual(dist_out.full_tensor(), out)
        self.assertEqual(dist_input.full_tensor(), input_tensor)

    
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_rotary_mul_backward_x_bsnd_cos_1s1d_replicate(self):
        """BSND场景下,反向计算过程中全部replicate的基础测试场景
        input:[B, S, N, D]
        cos:[1, S, 1, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="BSND", cos_layout="1S1D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_bsnd_cos_bs1d_replicate(self):
        """BSND场景下,反向计算过程中全部replicate的基础测试场景
        input:[B, S, N, D]
        cos:[B, S, 1, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="BSND", cos_layout="BS1D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_bsnd_cos_bsnd_replicate(self):
        """BSND场景下,反向计算过程中全部replicate的基础测试场景
        input:[B, S, N, D]
        cos:[B, S, N, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="BSND", cos_layout="BSND")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_bnsd_cos_11sd_replicate(self):
        """BNSD场景下,反向计算过程中全部replicate的基础测试场景
        input:[B, N, S, D]
        cos:[1, 1, S, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="BNSD", cos_layout="11SD")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_bnsd_cos_b1sd_replicate(self):
        """BNSD场景下,反向计算过程中全部replicate的基础测试场景
        input:[B, N, S, D]
        cos:[B, 1, S, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="BNSD", cos_layout="B1SD")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_bnsd_cos_bnsd_replicate(self):
        """BNSD场景下,反向计算过程中全部replicate的基础测试场景
        input:[B, N, S, D]
        cos:[B, N, S, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="BNSD", cos_layout="BNSD")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_sbnd_cos_s11d_replicate(self):
        """SBND场景下,反向计算过程中全部replicate的基础测试场景
        input:[S, B, N, D]
        cos:[S, 1, 1, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="SBND", cos_layout="S11D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_sbnd_cos_sb1d_replicate(self):
        """SBND场景下,反向计算过程中全部replicate的基础测试场景
        input:[S, B, N, D]
        cos:[S, B, 1, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="SBND", cos_layout="SB1D")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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
    def test_npu_rotary_mul_backward_x_sbnd_cos_sbnd_replicate(self):
        """SBND场景下,反向计算过程中全部replicate的基础测试场景
        input:[S, B, N, D]
        cos:[S, B, N, D]
        """
        B = 16
        N = 16
        S = 64
        D = 32
        device_mesh = self.build_device_mesh()
        input_tensor, cos_tensor, sin_tensor, grad_out = generate_data_backward(B, S, N, D, input_layout="SBND", cos_layout="SBND")
        out = torch_npu.npu_rotary_mul(input_tensor, cos_tensor, sin_tensor)
        out.backward(grad_out)
        dinput = input_tensor.grad
        dcos = cos_tensor.grad
        dsin = sin_tensor.grad
        dist_input = distribute_tensor(input_tensor, device_mesh, [Replicate()])
        dist_cos = distribute_tensor(cos_tensor, device_mesh, [Replicate()])
        dist_sin = distribute_tensor(sin_tensor, device_mesh, [Replicate()])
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

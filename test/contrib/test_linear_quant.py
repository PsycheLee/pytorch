import unittest
import torch
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.contrib.module import LinearQuant

DEVICE_NAME = torch_npu.npu.get_device_name(0)[:10]


class TestLinearQuant(TestCase):

    def npu_linear_quant(self, in_features, out_features, x1, x2, scale, output_dtype=torch.float16):
        model = LinearQuant(in_features, out_features, bias=False, pertoken_scale=False, offset=False,
                            output_dtype=output_dtype)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        output = model(x1)
        return output

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P',
        "OP `QuantBatchMatmulV3` is not supported on 910A or 310P, skip this ut for this device type!")
    def test_npu_linear_quant(self):
        x1 = torch.randint(-1, 1, (1, 2), dtype=torch.int32).npu()
        x2 = torch.randint(-1, 1, (128, 2), dtype=torch.int32).npu()
        scale = torch.randn(1, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, output_dtype=torch.float16)
        in_features = 2
        out_features = 128
        npu_out = self.npu_linear_quant(in_features, out_features, x1, x2, scale)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P',
        "OP `QuantBatchMatmulV3` is not supported on 910A or 310P, skip this ut for this device type!")
    def test_npu_linear_quant_out_bf16(self):
        x1 = torch.randint(-1, 1, (1, 5), dtype=torch.int8).npu()
        x2 = torch.randint(-1, 1, (128, 5), dtype=torch.int8).npu()
        scale = torch.randn(1, dtype=torch.float32).npu()
        out_dtype = torch.bfloat16
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, output_dtype=out_dtype)
        in_features = 5
        out_features = 128
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=False, output_dtype=out_dtype)
        model.weight.data = x2
        model.scale.data = scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P',
        "OP `QuantBatchMatmulV3` is not supported on 910A or 310P, skip this ut for this device type!")
    def test_npu_linear_quant_out_int32(self):
        x1 = torch.randint(-1, 1, (1, 5), dtype=torch.int8).npu()
        x2 = torch.randint(-1, 1, (128, 5), dtype=torch.int8).npu()
        scale = torch.randn(1, dtype=torch.float32).npu()
        out_dtype = torch.int32
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, output_dtype=out_dtype)
        in_features = 5
        out_features = 128
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=False, output_dtype=out_dtype)
        model.weight.data = x2
        model.scale.data = scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_fp8_pertensor(self):
        x1 = torch.randint(-5, 5, (38, 16), dtype=torch.float8_e4m3fn).npu()
        x2 = torch.randint(-5, 5, (112, 16), dtype=torch.float8_e5m2).npu()
        scale = torch.randn(1, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, output_dtype=torch.float32)
        in_features = 16
        out_features = 112
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=False, output_dtype=torch.float32)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.0001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_hif8_perchannel(self):
        x1 = torch.randint(-5, 5, (224, 64), dtype=torch.int8).npu()
        x2 = torch.randint(-5, 5, (8360, 64), dtype=torch.int8).npu()
        scale = torch.randn(8360, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, output_dtype=torch.float16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        in_features = 64
        out_features = 8360
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=False, output_dtype=torch.float16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_int8_pertoken(self):
        x1 = torch.randint(-5, 5, (4183, 1088), dtype=torch.int8).npu()
        x2 = torch.randint(-5, 5, (960, 1088), dtype=torch.int8).npu()
        scale = torch.randn(1, dtype=torch.float32).npu()
        pertoken_scale = torch.randn(4183, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, output_dtype=torch.bfloat16)
        in_features = 1088
        out_features = 960
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, output_dtype=torch.bfloat16)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_fp8_pertoken(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.float8_e4m3fn).npu()
        x2 = torch.randint(-5, 5, (2560, 320), dtype=torch.float8_e4m3fn).npu()
        scale = torch.randn(2560, dtype=torch.float32).npu()
        pertoken_scale = torch.randn(8192, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, output_dtype=torch.float16)
        in_features = 320
        out_features = 2560
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, output_dtype=torch.float16)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_hif8_pertoken(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int8).npu()
        x2 = torch.randint(-5, 5, (2560, 320), dtype=torch.int8).npu()
        scale = torch.randn(2560, dtype=torch.float32).npu()
        pertoken_scale = torch.randn(8192, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, output_dtype=torch.float32, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        in_features = 320
        out_features = 2560
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, output_dtype=torch.float32, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.0001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_fp8_doublescale(self):
        x1 = torch.randint(-5, 5, (236, 544), dtype=torch.float8_e5m2).npu()
        x2 = torch.randint(-5, 5, (568, 544), dtype=torch.float8_e5m2).npu()
        scale = torch.randn(1, dtype=torch.float32).npu()
        pertoken_scale = torch.randn(1, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, output_dtype=torch.float32)
        in_features = 544
        out_features = 568
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, output_dtype=torch.float32)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.0001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_hif8_doublescale(self):
        x1 = torch.randint(-5, 5, (30, 32), dtype=torch.int8).npu()
        x2 = torch.randint(-5, 5, (8, 32), dtype=torch.int8).npu()
        scale = torch.randn(1, dtype=torch.float32).npu()
        pertoken_scale = torch.randn(1, dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, output_dtype=torch.bfloat16)
        in_features = 32
        out_features = 8
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, output_dtype=torch.bfloat16)
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_mxfp8(self):
        x1 = torch.randint(-5, 5, (112, 944), dtype=torch.float8_e4m3fn).npu()
        x2 = torch.randint(-5, 5, (184, 944), dtype=torch.float8_e4m3fn).npu()
        scale = torch.randint(-5, 5, (184, 15, 2), dtype=torch.int8).npu()
        pertoken_scale = torch.randint(-5, 5, (112, 15, 2), dtype=torch.int8).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
        in_features = 944
        out_features = 184
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_mxfp4(self):
        x1 = torch.randint(-5, 5, (112, 944), dtype=torch.float8_e4m3fn).npu()
        x2 = torch.randint(-5, 5, (184, 944), dtype=torch.float8_e4m3fn).npu()
        scale = torch.randint(-5, 5, (184, 30, 2), dtype=torch.int8).npu()
        pertoken_scale = torch.randint(-5, 5, (112, 30, 2), dtype=torch.int8).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, x1_dtype=torch_npu.float4_e1m2fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
        in_features = 944
        out_features = 184
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, x1_dtype=torch_npu.float4_e1m2fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_hif8_perblock(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int8).npu()
        x2 = torch.randint(-5, 5, (2560, 320), dtype=torch.int8).npu()
        scale = torch.randint(-5, 5, (20, 3), dtype=torch.float32).npu()
        pertoken_scale = torch.randint(-5, 5, (64, 3), dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, output_dtype=torch.bfloat16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, group_sizes=[128, 128, 128])
        in_features = 320
        out_features = 2560
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, output_dtype=torch.bfloat16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, group_sizes=[128, 128, 128])
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.001)

    @unittest.skipIf(DEVICE_NAME == 'Ascend910A' or DEVICE_NAME == 'Ascend310P' or DEVICE_NAME == 'Ascend910B',
        "OP `QuantBatchMatmulV3` and this quantization mode is not supported on 910A, 310P or 910B, skip this ut for this device type!")
    def test_npu_linear_quant_fp8_pertile(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.float8_e5m2).npu()
        x2 = torch.randint(-5, 5, (2560, 320), dtype=torch.float8_e5m2).npu()
        scale = torch.randint(-5, 5, (20, 3), dtype=torch.float32).npu()
        pertoken_scale = torch.randint(-5, 5, (64, 3), dtype=torch.float32).npu()
        supported_output = torch_npu.npu_quant_matmul(x1, x2.t(), scale, pertoken_scale=pertoken_scale, output_dtype=torch.float32, group_sizes=[128, 128, 128])
        in_features = 320
        out_features = 2560
        model = LinearQuant(in_features, out_features, bias=False, offset=False, pertoken_scale=True, output_dtype=torch.float32, group_sizes=[128, 128, 128])
        model = model.npu()
        model.weight.data = x2
        model.scale.data = scale
        model.pertoken_scale.data = pertoken_scale
        npu_out = model(x1)
        self.assertRtolEqual(supported_output, npu_out, 0.0001)

if __name__ == "__main__":
    run_tests()
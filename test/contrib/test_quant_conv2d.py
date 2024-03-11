import unittest
import torch
import torch_npu
import torchair as tng

from torchair.configs.compiler_config import CompilerConfig
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.contrib.module import QuantConv2d

DEVICE_NAME = torch_npu.npu.get_device_name(0)[:10]


class TestLinearWeightQuant(TestCase):

    def npu_quant_conv2d(self, input, weight, scale, bias_flag, bias,
                         in_c, out_c, k_size, strides, pads, dilations):
        torch_npu.npu.set_device(0)
        config = CompilerConfig()
        npu_backend = tng.get_npu_backend(compiler_config=config)

        model = QuantConv2d(in_c, out_c, k_size, "float16", strides,
                            pads, dilations, 1, bias=bias_flag, offset=False, offset_x=0,
                            round_mode='rint')
        model = model.npu()
        model.weight.data = weight
        model.scale.data = scale
        if bias_flag:
            model.bias.data = bias
        with torch.no_grad():
            static_graph_model = torch.compile(model, backend=npu_backend, dynamic=False)
            npu_out = static_graph_model(input)
        return npu_out

    @unittest.skipIf(DEVICE_NAME != 'Ascend310P',
                     "OP `QuantConv2d` is only supported on 310P, skip this ut for this device type!")
    @unittest.skipIf(torch.__version__ != "2.1.0" and torch.__version__ != "2.2.0",
                     "OP `QuantConv2d` is only supported on torch v2.1.0 and v2.2.0, "
                     "skip this ut for this torch version")
    def test_npu_linear_weight_quant(self):
        input = torch.randint(-1, 1, (1, 1, 4, 4), dtype=torch.int8)
        weight = torch.randint(-1, 1, (1, 1, 3, 3), dtype=torch.int8)
        scale = torch.randint(-1, 1, (1,), dtype=torch.int64)
        bias = torch.randint(-1, 1, (1,), dtype=torch.int32)
        self.npu_quant_conv2d(input, weight, scale, True, bias,
                              1, 1, (3, 3), (1, 1), (1, 1), (1, 1))


if __name__ == "__main__":
    run_tests()

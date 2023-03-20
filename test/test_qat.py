# Copyright (c) 2020 Huawei Technologies Co., Ltd
# Copyright (c) 2019, Facebook CORPORATION.
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import math
import unittest
import numpy as np

import torch
import torch.nn as nn
import torch.nn.quantized as nnq
from torch_npu.testing.testcase import TestCase, run_tests
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx
try:
    from torchvision.models import resnet18
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
skipIfNoTorchVision = unittest.skipIf(not HAS_TORCHVISION, "no torchvision")
import torch_npu


class TestQat(TestCase):
    def _assert_almostEqual(self, a, b, rtol, atol, equal_nan):
        assert np.allclose(a, b, rtol, atol, equal_nan)

    def _check_layer_fusion_eq(self, input_size, model, model_fused):
        model.eval()
        model_fused.eval()
        for _ in range(100):
            input_test = torch.randn(input_size)
            output = model(input_test).detach().numpy()
            output_fused = model_fused(input_test).detach().numpy()
            self._assert_almostEqual(a=output,
                                     b=output_fused,
                                     rtol=1e-03,
                                     atol=1e-06,
                                     equal_nan=False)

    def test_conv_bn_relu_fusion(self):
        class M(nn.Module):
            def __init__(self):
                super(M, self).__init__()
                self.quant = torch.ao.quantization.QuantStub()
                self.dequant = torch.ao.quantization.DeQuantStub()
                self.conv = nn.Conv2d(1, 1, 1)
                self.bn = nn.BatchNorm2d(1)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.quant(x)
                x = self.conv(x)
                x = self.bn(x)
                x = self.relu(x)
                x = self.dequant(x)
                return x

        basic_model = M()
        basic_model.eval()
        basic_model_fused = torch.ao.quantization.fuse_modules(basic_model, [['conv', 'bn', 'relu']])
        self._check_layer_fusion_eq([1, 1, 1, 1], basic_model, basic_model_fused)

    def test_linear_relu_fusion(self):
        class M(nn.Module):
            def __init__(self):
                super(M, self).__init__()
                self.quant = torch.ao.quantization.QuantStub()
                self.dequant = torch.ao.quantization.DeQuantStub()
                self.linear = nn.Linear(1, 1)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.quant(x)
                x = self.linear(x)
                x = self.relu(x)
                x = self.dequant(x)
                return x

        basic_model = M()
        basic_model_fused = torch.ao.quantization.fuse_modules(basic_model, [['linear', 'relu']])
        self._check_layer_fusion_eq([1], basic_model, basic_model_fused)

    @skipIfNoTorchVision
    def test_resnet_fusion(self):
        resnet = resnet18(num_classes=10, pretrained=False)
        resnet_fused = copy.deepcopy(resnet)
        resnet_fused.eval()
        resnet_fused = torch.ao.quantization.fuse_modules(model=resnet_fused,
                                                          modules_to_fuse=[['conv1', 'bn1', 'relu']],
                                                          inplace=True)

        for child_name, child in resnet_fused.named_children():
            if "layer" in child_name:
                for _, basic_block in child.named_children():
                    torch.ao.quantization.fuse_modules(model=basic_block,
                                                       modules_to_fuse=[['conv1', 'bn1'],['conv2', 'bn2']],
                                                       inplace=True)
        self._check_layer_fusion_eq([1, 3, 32, 32], resnet, resnet_fused)

    def _train_one_epoch_npu(self,
                             model,
                             lr,
                             momentum,
                             input_shape,
                             output_shape):
        try:
            model.to('npu:0')
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
            model.train()
            test_input = torch.rand(input_shape).npu()
            test_label = torch.rand(output_shape).npu()
            output = model(test_input)
            loss = criterion(output, test_label)
            loss.backward()
            optimizer.step()
        except (ValueError, EOFError):
            print("QAT training failed. ")

    @skipIfNoTorchVision
    def test_qat_training_npu(self):
        resnet = resnet18(num_classes=10, pretrained=False)
        class QuantizadModel(nn.Module):
            def __init__(self, model):
                super(QuantizadModel, self).__init__()
                self.quant = torch.ao.quantization.QuantStub()
                self.dequant = torch.ao.quantization.DeQuantStub()
                self.model_fp = model
            def forward(self, x):
                x = self.quant(x)
                x = self.model_fp(x)
                x = self.dequant(x)
                return x

        quantized_resnet = QuantizadModel(resnet)

        self._train_one_epoch_npu(model=quantized_resnet,
                                  lr=1e-1,
                                  momentum=0.9,
                                  input_shape=[10, 3, 32, 32],
                                  output_shape=[10, 10])

    def test_qengine_status(self):
        suppoerted_engines = torch.backends.quantized.supported_engines
        suppoerted_engines.remove('none')
        engine_num = len(suppoerted_engines)
        self.assertNotEqual(engine_num, 0, "Can't find available qengine.")

    @skipIfNoTorchVision
    def test_qat_model_convert(self):
        resnet = resnet18(num_classes=10, pretrained=False)

        class QuantizadResNet(nn.Module):
            def __init__(self, model):
                super(QuantizadResNet, self).__init__()
                self.quant = torch.ao.quantization.QuantStub()
                self.dequant = torch.ao.quantization.DeQuantStub()
                self.model_fp = model

            def forward(self, x):
                x = self.quant(x)
                x = self.model_fp(x)
                x = self.dequant(x)
                return x

        quantized_resnet = QuantizadResNet(resnet)
        for backend in torch.backends.quantized.supported_engines:
            if backend != 'none':
                torch.backends.quantized.engine = backend
                try:
                    torch.ao.quantization.prepare_qat(quantized_resnet, inplace=True)
                    quantized_resnet = torch.ao.quantization.convert(quantized_resnet, inplace=True)
                except EOFError:
                    print("QAT prepare and convert failed. ")

    def test_qat_fx(self):
        class Net(nn.Module):
            def __init__(self):
                super(Net, self).__init__()
                self.relu1 = nn.ReLU()
                self.conv1 = nn.Conv2d(1, 6, 5)
                self.linear1 = nn.Linear(120, 1)

            def forward(self, x):
                x = self.relu1(self.conv1(x))
                y = self.linear1(x.view(-1))
                return y

        test_fx_model = Net()
        test_fx_model.to('npu:0')
        qconfig_dict = {"": torch.ao.quantization.get_default_qconfig('qnnpack')}
        try:
            test_fx_model.train()
            test_fx_model = prepare_qat_fx(test_fx_model, qconfig_dict)
            test_fx_model.eval()
            test_fx_model = convert_fx(test_fx_model)
        except EOFError:
            print("QAT fx test failed. ")


if __name__ == '__main__':
    run_tests()

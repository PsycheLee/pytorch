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
import unittest

import torch
import torch.nn as nn
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

try:
    import torchvision
    from torchvision import datasets, transforms
    from torchvision.models import resnet18
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
skipIfNoTorchVision = unittest.skipIf(not HAS_TORCHVISION, "no torchvision")


class TestQat(TestCase):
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

    @skipIfNoTorchVision
    def test_qat_training_npu(self):
        resnet = resnet18(num_classes=10, pretrained=False)
        train_loader, test_loader = self._load_dataset_only_for_test()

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
        trained_model_cpu = self._qat_training_only_for_test(model=quantized_resnet,
                                                             train_loader=train_loader,
                                                             lr=1e-4,
                                                             momentum=0.9,
                                                             num_epoch=3,
                                                             device='cpu')

        trained_model_npu = self._qat_training_only_for_test(model=quantized_resnet,
                                                             train_loader=train_loader,
                                                             lr=1e-4,
                                                             momentum=0.9,
                                                             num_epoch=3,
                                                             device='npu')

        trained_model_npu.to('cpu')
        acc_cpu = self._eval_qat_acc(model=trained_model_cpu, test_loader=test_loader, device='cpu')
        acc_npu = self._eval_qat_acc(model=trained_model_npu, test_loader=test_loader, device='cpu')
        self.assertRtolEqual(acc_npu, acc_cpu)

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
                torch.ao.quantization.prepare_qat(quantized_resnet, inplace=True)
                quantized_resnet = torch.ao.quantization.convert(quantized_resnet, inplace=True)

    def test_qat_fx(self):
        class Net(nn.Module):
            def __init__(self):
                super(Net, self).__init__()
                self.w = torch.ones(5, 5)
                self.b = torch.zeros(5)

            def forward(self, x):
                return torch.nn.functional.linear(x, self.w, self.b)

        test_fx_model = Net()
        test_fx_model.to('npu:0')
        qconfig_dict = {"": torch.ao.quantization.get_default_qconfig('qnnpack')}
        test_fx_model.train()
        prepared_fx_model_npu = prepare_qat_fx(test_fx_model, qconfig_dict)
        prepared_fx_model_cpu = prepare_qat_fx(test_fx_model, qconfig_dict).cpu()

        convert_fx_model_npu = convert_fx(prepared_fx_model_npu)
        convert_fx_model_cpu = convert_fx(prepared_fx_model_cpu)

    def _check_layer_fusion_eq(self, input_size, model, model_fused):
        model.eval()
        model_fused.eval()
        for _ in range(10):
            input_test = torch.randn(input_size)
            output = model(input_test).detach().numpy()
            output_fused = model_fused(input_test).detach().numpy()
            self.assertRtolEqual(output, output_fused)

    @skipIfNoTorchVision
    def _load_dataset_only_for_test(self):
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding= 4),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
        ])

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        train_set = torchvision.datasets.CIFAR10(root=".", train=True, download=True, transform=train_transform)
        test_set = torchvision.datasets.CIFAR10(root=".", train=False, download=True, transform=test_transform)

        train_sampler = torch.utils.data.RandomSampler(train_set)
        test_sampler = torch.utils.data.SequentialSampler(test_set)

        train_loader = torch.utils.data.DataLoader(
            dataset=train_set, batch_size=128,
            sampler=train_sampler, num_workers=4
        )

        test_loader = torch.utils.data.DataLoader(
            dataset=test_set, batch_size=256,
            sampler=test_sampler, num_workers=4
        )
        return train_loader, test_loader

    def _qat_training_only_for_test(self, model, train_loader, lr, momentum, num_epoch, device):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
        model.train()
        model.to(device)
        for _ in range(num_epoch):
            for inputs, labels in train_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                output = model(inputs)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()
        return model

    def _eval_qat_acc(self, model, test_loader, device):
        correct_num = 0
        for inputs, labels in test_loader:
            inputs.to(device)
            labels.to(device)
            output = model(inputs)
            _, preds = torch.max(output, 1)
            correct_num += torch.sum(preds == labels.data)
        eval_acc = correct_num / len(test_loader.dataset)
        return eval_acc


if __name__ == '__main__':
    run_tests()

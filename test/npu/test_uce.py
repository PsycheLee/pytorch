import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU


class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)


class TestStopDevice(TestCase):

    def setUp(self):
        data = torch.randn(100, 10)
        targets = torch.randn(100, 1)
        self.dataset = TensorDataset(data, targets)
        self.dataloader = DataLoader(self.dataset, batch_size=10)

        self.model = SimpleModel().to('npu')
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.criterion = nn.MSELoss()

    def train_step(self, inputs, labels):
        self.optimizer.zero_grad()
        outputs = self.model(inputs)
        loss = self.criterion(outputs, labels)
        loss.backward()
        self.optimizer.step()
        torch.npu.synchronize()

    def train_and_stop_device(self):
        self.model.train()
        for epoch in range(10):
            for i, (inputs, labels) in enumerate(self.dataloader):
                inputs, labels = inputs.to('npu'), labels.to('npu')
                self.train_step(inputs, labels)

                if epoch == 0 and i == 0:
                    torch_npu.npu.stop_device(0)
                    print("Called torch_npu.npu.stop_device()")
    
    def stop_and_restart_device(self):
        self.model.train()
        for epoch in range(10):
            for i, (inputs, labels) in enumerate(self.dataloader):
                try:
                    inputs, labels = inputs.to('npu'), labels.to('npu')
                    self.train_step(inputs, labels)
                    if epoch == 0 and i == 0:
                        torch_npu.npu.stop_device(0)
                        print("Called torch_npu.npu.stop_device()")
                except RuntimeError as e:
                    print(f"Catch RuntimeError as excepted: {e}")
                    torch_npu.npu.restart_device(0)
                    
    def test_stop_device(self):
        with self.assertRaises(RuntimeError):
            self.train_and_stop_device()

    def test_restart_device(self):
        self.stop_and_restart_device()

if __name__ == '__main__':
    run_tests()
import torch
import logging
import os

class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = torch.nn.ReLU()
    def forward(self, data1):
        relu_01 = self.relu(data1)
        reshape_01 = torch.reshape(relu_01, (1, 32, 1, 128))
        softmax_01 = torch.nn.functional.softmax(reshape_01, dim=1)
        sqrt_01 = torch.sqrt(softmax_01)
        relu_02 = self.relu(sqrt_01)
        square_01 = torch.square(relu_02)
        add_01 = torch.add(square_01, square_01)
        return square_01

data1 = torch.randn(4096,device='cpu')

cpu_mode = Network()
cpu_mode_cpu = cpu_mode.to('cpu')

cpu_mode = torch.compile(cpu_mode_cpu)
cpu_out = cpu_mode(data1).detach().numpy()
print(cpu_out)
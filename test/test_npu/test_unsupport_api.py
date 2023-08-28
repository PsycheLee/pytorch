import torch
import torch.nn as nn

import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(10, 5)
    
    def forward(self, x):
        return self.fc(x)

class ScriptModel(nn.Module):
    def __init__(self):
        super(ScriptModel, self).__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, x, h):
        return torch.tanh(self.linear(x) + h)

class TestPtaUnsupportApi(TestCase):
    def test_Tensor_is_shared(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            input_tensor = torch.tensor([1, 2, 3]).npu()
            input_tensor.is_shared()
    
    def test_Tensor_share_memory_(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            input_tensor = torch.tensor([1, 2, 3]).npu()
            input_tensor.share_memory_()
    
    def test_data_parallel(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = SimpleModel().npu()
            input_tensor = torch.randn(64, 10)
            model = nn.parallel.data_parallel(model, input_tensor)
    
    def test_DataParallel(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = SimpleModel().npu()
            model = nn.DataParallel(model)

    def test_Module_share_memory(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = SimpleModel().npu()
            model.share_memory()

    def test_ScriptModule_register_parameter(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = ScriptModel().npu()
            x, h = torch.rand(3, 4).npu(), torch.rand(3, 4).npu()
            traced_cell = torch.jit.trace(model, (x, h))
            traced_cell.register_parameter("test_parameter", torch.nn.Parameter(torch.ones(1, 1)))
    
    def test_ScriptModule_add_module(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = ScriptModel().npu()
            x, h = torch.rand(3, 4).npu(), torch.rand(3, 4).npu()
            traced_cell = torch.jit.trace(model, (x, h))
            extra_linear = nn.Linear(5, 2)
            traced_cell.add_module("extra_linear", extra_linear)
    
    def test_ScriptModule_register_buffer(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = ScriptModel().npu()
            x, h = torch.rand(3, 4).npu(), torch.rand(3, 4).npu()
            traced_cell = torch.jit.trace(model, (x, h))
            traced_cell.register_buffer("test_buff", torch.zeros(3))

    def test_ScriptModule_register_module(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = ScriptModel().npu()
            x, h = torch.rand(3, 4).npu(), torch.rand(3, 4).npu()
            traced_cell = torch.jit.trace(model, (x, h))
            extra_linear = nn.Linear(5, 2)
            traced_cell.register_module("extra_linear", extra_linear)

    def test_ScriptModule_bfloat16(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            model = ScriptModel().npu()
            x, h = torch.rand(3, 4).npu(), torch.rand(3, 4).npu()
            traced_cell = torch.jit.trace(model, (x, h))
            traced_cell.bfloat16()

    def test_nested_tensor(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            a = torch.arange(3, dtype = torch.float).npu()
            b = torch.arange(3, dtype = torch.float).npu()
            nt = torch.nested.nested_tensor([a, b])

    def test_as_nested_tensor(self):
        with self.assertRaisesRegex(RuntimeError, r"(.*) is not supported in npu."):
            a = torch.arange(3, dtype = torch.float).npu()
            b = torch.arange(3, dtype = torch.float).npu()
            nt = torch.nested.as_nested_tensor([a, b])
if __name__ == "__main__":
    run_tests()

    

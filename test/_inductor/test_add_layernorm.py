import torch
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
import torch_npu



class TestAddLayerNorm(TestUtils):
    def add_LayerNorm(self, a, b):
        x = a + b
        mean = torch.mean(x, dim=2, keepdim=True)
        var = torch.mean((x - mean) ** 2, dim=2, keepdim=True) + 1e-5
        y = (x - mean) / torch.sqrt(var)
        return y

    def test_add_layernorm(self):
        Z = 64
        X = 512
        Y = 256
        hidden_states = torch.randn((Z, X, Y), dtype=torch.float32).npu()
        add_layer = torch.randn((Z, X, Y), dtype=torch.float32).npu()

        eagerOutput = self.add_LayerNorm(hidden_states, add_layer)
        comp_func = torch.compile(self.add_LayerNorm, backend="inductor", dynamic=False)
        output = comp_func(hidden_states, add_layer)
        self.assertEqual(eagerOutput, output, rtol=1e-4, atol=1e-4)

if __name__ == "__main__":
    run_tests()




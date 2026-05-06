# Owner(s): ["module: nn"]

"""
Add validation cases for torch.nn.models APIs on NPU:
1. test/test_modules.py from PyTorch community lacks sufficient API validations, so this file is added.
2. This file validates torch.nn.Module, torch.nn.Module.state_dict, torch.nn.ModuleDict, torch.nn.ModuleList (extendable).
"""

import re
import warnings

import torch_npu

import torch
import torch.nn as nn
from torch.testing._internal.common_utils import run_tests, TestCase


device = torch.device("npu:0")


class TestNPUModuleAPIs(TestCase):
    def test_module_device_consistency(self):
        """Check that all parameters and buffers are moved to the target NPU device."""
        m = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.BatchNorm1d(20)).to(device)

        for p in m.parameters():
            self.assertEqual(p.device, device)
        for b in m.buffers():
            self.assertEqual(b.device, device)

    def test_module_state_dict(self):
        """Verify state_dict save/load consistency across modules on NPU."""
        base = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.BatchNorm1d(20))
        m = nn.Module()
        m.dict = nn.ModuleDict({"linear": nn.Linear(10, 20), "base": base})
        m.list = nn.ModuleList([nn.Linear(20, 30), base])
        m.to(device)

        sd = m.state_dict()
        torch.npu.synchronize()

        for v in sd.values():
            self.assertEqual(v.device, device)

        base2 = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.BatchNorm1d(20))
        m2 = nn.Module()
        m2.dict = nn.ModuleDict({"linear": nn.Linear(10, 20), "base": base2})
        m2.list = nn.ModuleList([nn.Linear(20, 30), base2])
        m2.load_state_dict(sd)
        m2.to(device)
        torch.npu.synchronize()

        for (n1, p1), (n2, p2) in zip(m.named_parameters(), m2.named_parameters()):
            self.assertTrue(torch.allclose(p1, p2))

    def test_moduledict_operations(self):
        """Check ModuleDict add/remove/index/iterate operations"""
        m = nn.ModuleDict({"a": nn.Linear(10, 20).to(device)})

        self.assertIn("a", m)
        m["b"] = nn.Linear(20, 30).to(device)
        self.assertEqual(m["b"].weight.device, device)
        del m["b"]
        self.assertNotIn("b", m)

        for sub in m.values():
            for p in sub.parameters():
                self.assertEqual(p.device, device)

    def test_modulelist_operations(self):
        """Test insertion, deletion, indexing, and iteration of ModuleDict."""
        m = nn.ModuleList([nn.Linear(20, 30).to(device), nn.BatchNorm1d(30).to(device)])

        self.assertEqual(m[0].weight.device, device)
        self.assertEqual(m[1].running_mean.device, device)

        m.append(nn.Linear(30, 40).to(device))
        m.insert(0, nn.Linear(10, 20).to(device))
        m.pop(-1)  # 修复：指定索引
        m.pop(0)  # 修复：指定索引

        self.assertEqual(len(m), 2)
        for sub in m:
            for p in sub.parameters():
                self.assertEqual(p.device, device)

    def test_nn_module_to(self):
        """Validate torch.nn.Module.to() behavior for device and dtype transformations."""
        m = nn.Linear(3, 5)
        self.assertIs(m, m.to("cpu"))
        self.assertIs(m, m.to("cpu", dtype=torch.float32))
        self.assertEqual(m.float(), m.to(torch.float32))
        self.assertRaises(RuntimeError, lambda: m.to("cpu", copy=True))

        if torch_npu.npu.is_available():
            for npu_dev in [
                "npu",
                "npu:0" if torch_npu.npu.device_count() == 1 else "npu:1",
            ]:
                m2 = m.npu(device=npu_dev)
                self.assertIs(m2, m2.to(npu_dev))
                self.assertEqual(m, m2.to("cpu"))
                self.assertEqual(m2, m.to(npu_dev))
                self.assertIs(m2, m2.to(dtype=torch.float32))
                self.assertEqual(m2.float(), m2.to(dtype=torch.float32))

    def test_module_to_argparse(self):
        """Ensure .to() raises TypeError for invalid argument combinations."""
        net = nn.Sequential(nn.Linear(3, 3)).npu()
        cpu = torch.device("cpu")
        npu = torch.device("npu:0")
        with self.assertRaises(TypeError):
            net.to(cpu, True)
        with self.assertRaises(TypeError):
            net.to(npu, True)
        with self.assertRaises(TypeError):
            net.to(torch.long)
        with self.assertRaises(TypeError):
            net.to(None, True)
        with self.assertRaises(TypeError):
            net.to(cpu, torch.long, True)
        with self.assertRaises(TypeError):
            net.to(npu, torch.long, True)
        with self.assertRaises(TypeError):
            net.to(cpu, dtype=torch.long, non_blocking=True)
        with self.assertRaises(TypeError):
            net.to(npu, dtype=torch.long, non_blocking=True)
        with self.assertRaises(TypeError):
            net.to([])
        with self.assertRaises(TypeError):
            net.to({}, non_blocking=True)
        with self.assertRaises(TypeError):
            net.to(torch.tensor(3, dtype=torch.long), non_blocking=True)
        with self.assertRaises(TypeError):
            net.to(cpu, torch.tensor(3, dtype=torch.long), non_blocking=True)
        with self.assertRaises(TypeError):
            net.to(npu, torch.tensor(3, dtype=torch.long), non_blocking=True)

    def test_to_complex(self):
        """Test conversion to complex dtype and corresponding warning behavior."""
        m = nn.Linear(3, 5).to(device)
        self.assertIs(m, m.to(device))
        for dtype in [torch.cfloat, torch.cdouble]:
            with warnings.catch_warnings(record=True) as w:
                # Trigger warning
                m.to(dtype)
                self.assertIs(m.weight.dtype, dtype)
                # Check warning occurs
                self.assertEqual(len(w), 1)
                self.assertTrue(
                    "Complex modules are a new feature" in str(w[-1].message)
                )

    def test_module_to_empty(self):
        """Validate behavior of meta tensors and materialization via to_empty()."""

        class MyModule(nn.Module):
            def __init__(self, in_features, out_features, device=None, dtype=None):
                super().__init__()
                factory_kwargs = {"device": device, "dtype": dtype}
                self.weight = nn.Parameter(
                    torch.randn(in_features, out_features, **factory_kwargs)
                )

            def forward(self, x):
                return x @ self.weight

        # Test meta module instantiation.
        input = torch.randn(5, 10, device=device, dtype=torch.float32)
        m = MyModule(10, 1, device="meta", dtype=torch.float32)
        m(input)

        # Test empty meta module error with torch.nn.Module.to().
        with self.assertRaisesRegex(
            NotImplementedError,
            re.escape("Cannot copy out of meta tensor; no data!"),
        ):
            m.to(device)

        # Test materializing meta module on a real device.
        m.to_empty(device=device)
        m(input)
        with torch.no_grad():
            torch.nn.init.kaiming_uniform_(m.weight)
        m(input)

        # Test creating meta module from materialized module.
        m.to_empty(device="meta")
        m(input)

    def test_module_to_empty_non_recursive(self):
        """Ensure to_empty(recurse=False) only materializes top-level parameters."""
        class Layer(nn.Module):
            def __init__(self, in_features, out_features):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(in_features, out_features))
                self.register_buffer("buf", torch.randn(out_features))

            def forward(self, x):
                return x @ self.weight + self.buf

        class MyModule(nn.Module):
            def __init__(self, in_features, out_features):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(in_features, out_features))
                self.register_buffer("buf1", torch.randn(out_features))
                self.layer = Layer(out_features, out_features)

            def forward(self, x):
                return self.layer(x @ self.weight + self.buf1)

        with torch.device("meta"):
            m = MyModule(3, 5)

        m.to_empty(device=device, recurse=False)

        # params/buffers of parent should have been materialized on device
        self.assertTrue(not m.weight.is_meta)
        self.assertTrue(not m.buf1.is_meta)

        # parameters/buffers of children submodules should still be on meta
        for p in (*m.layer.parameters(), *m.layer.buffers()):
            self.assertTrue(p.is_meta)

    def test_train_errors_for_invalid_mode(self):
        """Check that invalid arguments to train() raise ValueError."""

        class SubclassNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.l1 = nn.Linear(2, 2)

            def forward(self, inputs):
                return self.l1(inputs)

        subclass_net = SubclassNet().npu()
        sequential_net = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)).npu()

        with self.assertRaises(ValueError):
            subclass_net.train("invalid_str")
        with self.assertRaises(ValueError):
            sequential_net.train(torch.device("cpu"))

    def test_type(self):
        """Test dtype conversion using .type() including NPU-specific types."""
        
        class MyModule(nn.Module):
            def __init__(self, in_features, out_features, device=None, dtype=None):
                super().__init__()
                factory_kwargs = {"device": device, "dtype": dtype}
                self.weight = nn.Parameter(
                    torch.randn(in_features, out_features, **factory_kwargs)
                )

            def forward(self, x):
                return x @ self.weight

        m = MyModule(3, 5, device=device, dtype=torch.float16)
        m2 = m.type(torch.float32)
        self.assertIs(m, m2)
        for param in m.parameters():
            self.assertEqual(param.dtype, torch.float32)
        for buffer in m.buffers():
            self.assertEqual(buffer.dtype, torch.float32)

        m3 = m.type("torch_npu.npu.BFloat16Tensor")
        self.assertIs(m, m3)
        for param in m.parameters():
            self.assertEqual(param.dtype, torch.bfloat16)
        for buffer in m.buffers():
            self.assertEqual(buffer.dtype, torch.bfloat16)

    def test_xpu_is_available(self):
        """Verify torch.xpu.is_available() returns a boolean (expected False here)."""
        result = torch.xpu.is_available()
        self.assertIsInstance(result, bool)
        self.assertEqual(result, False)

    def test_zero_grad(self):
        """Validate zero_grad behavior including gradient reset and accumulation."""
        i = torch.randn(2, 5, requires_grad=True, device=device)
        module = nn.Linear(5, 5, device=device)
        for p in module.parameters():
            p.requires_grad = False
        module.zero_grad()

        module.weight.requires_grad = True
        module.zero_grad()
        self.assertIsNone(module.weight.grad)  # uninitialized grad

        module(i).sum().backward()
        self.assertIsNotNone(module.weight.grad)
        self.assertGreater(module.weight.grad.data.abs().sum(), 0)
        module.zero_grad()
        self.assertIsNone(module.weight.grad)

        module.bias.requires_grad = True
        module.zero_grad()
        self.assertIsNone(module.weight.grad)
        self.assertIsNone(module.bias.grad)
        module(i).sum().backward()
        self.assertIsNotNone(module.weight.grad)
        self.assertIsNotNone(module.bias.grad)
        self.assertGreater(module.weight.grad.data.abs().sum(), 0)
        self.assertGreater(module.bias.grad.data.abs().sum(), 0)
        module.zero_grad(set_to_none=False)  # Force set to zeros.
        self.assertEqual(module.weight.grad.data, module.weight.data.clone().zero_())
        self.assertEqual(module.bias.grad.data, module.bias.data.clone().zero_())

        module.zero_grad()
        self.assertIsNone(module.weight.grad)
        self.assertIsNone(module.bias.grad)


if __name__ == "__main__":
    run_tests()

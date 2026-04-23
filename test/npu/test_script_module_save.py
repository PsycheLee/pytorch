"""Test cases for torch.jit.ScriptModule.save API alignment.

This module tests the torch.jit.ScriptModule.save method on NPU,
verifying that scripted module serialization/deserialization works
correctly when models are placed on NPU devices.

API under test:
    - torch.jit.ScriptModule.save(f, **kwargs)

Scenario: Scene 1 (upstream has tests, torch-npu has no dedicated tests)
Submit path: test/

Related issue: TBD
"""

import io
import os
import tempfile

import torch
import torch.nn as nn
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

torch_npu.npu.set_device("npu:0")


class SimpleModule(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)


class ConvModule(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 3, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        return self.relu(x)


class ModuleWithSubmodules(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(4, 8)
        self.linear2 = nn.Linear(8, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.linear1(x))
        return self.linear2(x)


class TestScriptModuleSave(TestCase):
    """Test torch.jit.ScriptModule.save on NPU."""

    def test_save_to_file_cpu_model(self):
        """Test saving a scripted CPU module to file."""
        model = SimpleModule()
        scripted = torch.jit.script(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            scripted.save(path)
            loaded = torch.jit.load(path)
            x = torch.randn(2, 4)
            self.assertEqual(scripted(x), loaded(x))

    def test_save_to_buffer_cpu_model(self):
        """Test saving a scripted CPU module to BytesIO buffer."""
        model = SimpleModule()
        scripted = torch.jit.script(model)

        buffer = io.BytesIO()
        torch.jit.save(scripted, buffer)
        buffer.seek(0)
        loaded = torch.jit.load(buffer)

        x = torch.randn(2, 4)
        self.assertEqual(scripted(x), loaded(x))

    def test_save_to_file_npu_model(self):
        """Test saving a scripted NPU module to file."""
        model = SimpleModule().npu()
        scripted = torch.jit.script(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model_npu.pt")
            scripted.save(path)
            loaded = torch.jit.load(path)
            x = torch.randn(2, 4).npu()
            result = loaded(x)
            expected = scripted(x)
            self.assertRtolEqual(
                result.detach().cpu(), expected.detach().cpu()
            )

    def test_save_to_buffer_npu_model(self):
        """Test saving a scripted NPU module to BytesIO buffer."""
        model = SimpleModule().npu()
        scripted = torch.jit.script(model)

        buffer = io.BytesIO()
        torch.jit.save(scripted, buffer)
        buffer.seek(0)
        loaded = torch.jit.load(buffer)

        x = torch.randn(2, 4).npu()
        result = loaded(x)
        expected = scripted(x)
        self.assertRtolEqual(
            result.detach().cpu(), expected.detach().cpu()
        )

    def test_save_with_extra_files(self):
        """Test saving with _extra_files parameter."""
        model = SimpleModule()
        scripted = torch.jit.script(model)

        extra_files = {"meta.txt": b"test_data", "info.json": b"{}"}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model_extra.pt")
            scripted.save(path, _extra_files=extra_files)

            loaded_extra = {"meta.txt": "", "info.json": ""}
            loaded = torch.jit.load(path, _extra_files=loaded_extra)
            self.assertEqual(loaded_extra["meta.txt"], b"test_data")
            self.assertEqual(loaded_extra["info.json"], b"{}")

            x = torch.randn(2, 4)
            self.assertEqual(scripted(x), loaded(x))

    def test_save_to_buffer_with_extra_files(self):
        """Test saving to buffer with _extra_files via save_to_buffer."""
        model = SimpleModule()
        scripted = torch.jit.script(model)

        extra_files = {"data.bin": b"\x00\xff\x01\xfe"}
        buffer = io.BytesIO(
            scripted.save_to_buffer(_extra_files=extra_files)
        )
        buffer.seek(0)

        loaded_extra = {"data.bin": ""}
        loaded = torch.jit.load(buffer, _extra_files=loaded_extra)
        self.assertEqual(loaded_extra["data.bin"], b"\x00\xff\x01\xfe")

    def test_save_conv_module(self):
        """Test saving a Conv2d-based scripted module."""
        model = ConvModule().npu()
        scripted = torch.jit.script(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "conv_model.pt")
            scripted.save(path)
            loaded = torch.jit.load(path)

            x = torch.randn(1, 1, 8, 8).npu()
            result = loaded(x)
            expected = scripted(x)
            self.assertRtolEqual(
                result.detach().cpu(), expected.detach().cpu()
            )

    def test_save_module_with_submodules(self):
        """Test saving a module with multiple submodules."""
        model = ModuleWithSubmodules().npu()
        scripted = torch.jit.script(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "sub_model.pt")
            scripted.save(path)
            loaded = torch.jit.load(path)

            x = torch.randn(3, 4).npu()
            result = loaded(x)
            expected = scripted(x)
            self.assertRtolEqual(
                result.detach().cpu(), expected.detach().cpu()
            )

    def test_save_jit_api(self):
        """Test saving via torch.jit.save (module-level function)."""
        model = SimpleModule().npu()
        scripted = torch.jit.script(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "api_model.pt")
            torch.jit.save(scripted, path)
            loaded = torch.jit.load(path)

            x = torch.randn(2, 4).npu()
            result = loaded(x)
            expected = scripted(x)
            self.assertRtolEqual(
                result.detach().cpu(), expected.detach().cpu()
            )

    def test_save_nonexistent_path_raises(self):
        """Test that saving to a nonexistent directory raises error."""
        model = SimpleModule()
        scripted = torch.jit.script(model)
        with self.assertRaises(RuntimeError):
            scripted.save("/nonexistent_dir/subdir/model.pt")

    def test_save_load_roundtrip_preserves_params(self):
        """Test that parameters are preserved after save/load roundtrip."""
        model = SimpleModule().npu()
        scripted = torch.jit.script(model)

        orig_weight = scripted.linear.weight.detach().cpu().clone()
        orig_bias = scripted.linear.bias.detach().cpu().clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "params_model.pt")
            scripted.save(path)
            loaded = torch.jit.load(path)

            loaded_weight = loaded.linear.weight.detach().cpu()
            loaded_bias = loaded.linear.bias.detach().cpu()

        self.assertEqual(orig_weight, loaded_weight)
        self.assertEqual(orig_bias, loaded_bias)

    def test_save_load_multiple_roundtrips(self):
        """Test multiple save/load roundtrips produce consistent results."""
        model = SimpleModule().npu()
        scripted = torch.jit.script(model)

        x = torch.randn(2, 4).npu()
        expected = scripted(x).detach().cpu()

        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(3):
                path = os.path.join(tmpdir, f"round_{i}.pt")
                scripted.save(path)
                scripted = torch.jit.load(path)
                result = scripted(x).detach().cpu()
                self.assertRtolEqual(expected, result)

    def test_save_traced_module(self):
        """Test saving a traced (not scripted) module."""
        model = SimpleModule().npu()
        x_example = torch.randn(2, 4).npu()
        traced = torch.jit.trace(model, x_example)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "traced_model.pt")
            traced.save(path)
            loaded = torch.jit.load(path)

            x = torch.randn(3, 4).npu()
            result = loaded(x).detach().cpu()
            expected = model(x).detach().cpu()
            self.assertRtolEqual(expected, result)


if __name__ == "__main__":
    run_tests()

# Owner(s): ["module: tests"]

import importlib.util
import sys
import types
from pathlib import Path

from torch_npu.testing.testcase import run_tests, TestCase


_TRITON_DRIVER_IMPORT_ERROR = None
_USING_SOURCE_FALLBACK = False


def _should_fallback_to_source_import(err):
    msg = str(err)
    return (
        "active drivers" in msg
        or "pybind11" in msg
        or "triton.backends.compiler" in msg
        or "triton not found" in msg
    )


def _load_overrides_from_source():
    repo_root = Path(__file__).resolve().parents[2]
    package_name = "torch_npu._inductor"
    module_name = f"{package_name}.npu_device"
    config_name = f"{package_name}.config"
    source_path = repo_root / "torch_npu" / "_inductor" / "npu_device.py"

    package = sys.modules.get(package_name)
    if package is None:
        package = types.ModuleType(package_name)
        package.__path__ = [str(source_path.parent)]
        sys.modules[package_name] = package

    config_module = types.ModuleType(config_name)

    class _DummyAOTInductor:
        debug_kernel = False

    config_module.aot_inductor = _DummyAOTInductor()
    sys.modules[config_name] = config_module

    spec = importlib.util.spec_from_file_location(module_name, source_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    if spec.loader is None:
        raise RuntimeError(f"Failed to load module spec for {module_name}")
    spec.loader.exec_module(module)
    return module.NewNPUDeviceOpOverrides


try:
    from torch_npu._inductor.npu_device import NewNPUDeviceOpOverrides
except Exception as err:
    if _should_fallback_to_source_import(err):
        NewNPUDeviceOpOverrides = _load_overrides_from_source()
        _TRITON_DRIVER_IMPORT_ERROR = err
        _USING_SOURCE_FALLBACK = True
    else:
        raise


class TestNpuDevice(TestCase):
    def test_aoti_get_stream(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.aoti_get_stream()
        excepted = "aoti_torch_get_current_npu_stream"
        self.assertEqual(result, excepted)

    def test_cpp_stream_type(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.cpp_stream_type()
        excepted = "aclrtStream"
        self.assertEqual(result, excepted)

    def test_abi_compatible_header(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.abi_compatible_header()
        self.assertIn("#include <fstream>", result)
        self.assertIn("#include <vector>", result)
        self.assertIn("#include <iostream>", result)
        self.assertIn("#include <string>", result)
        self.assertIn("#include <tuple>", result)
        self.assertIn("#include <unordered_map>", result)
        self.assertIn("#include <memory>", result)
        self.assertIn("#include <filesystem>", result)
        self.assertIn("#include <assert.h>", result)
        self.assertIn("#include <stdbool.h>", result)
        self.assertIn("#include <sys/syscall.h>", result)
        self.assertIn("#include <torch_npu/csrc/framework/OpCommand.h>", result)
        self.assertIn("#include <torch_npu/csrc/core/npu/NPUStream.h>", result)
        self.assertIn('#include "runtime/runtime/rt.h"', result)

    def test_cpp_aoti_stream_guard(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.cpp_aoti_stream_guard()
        excepted = "AOTINpuStreamGuard"
        self.assertEqual(result, excepted)

    def test_cpp_aoti_device_guard(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.cpp_aoti_device_guard()
        excepted = "AOTINpuGuard"
        self.assertEqual(result, excepted)

    def test_device_guard(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.device_guard(0)
        excepted = "torch.npu.utils.device(0)"
        self.assertEqual(result, excepted)

    def test_synchronize(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.synchronize()
        excepted = """
                stream = torch.npu.current_stream()
                stream.synchronize()
                """
        self.assertEqual(result, excepted)

    def test_set_device(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.set_device(0)
        excepted = "torch.npu.set_device(0)"
        self.assertEqual(result, excepted)

    def test_import_get_raw_stream_as(self):
        overrides = NewNPUDeviceOpOverrides()
        result = overrides.import_get_raw_stream_as("test_name")
        excepted = "from torch_npu._inductor import get_current_raw_stream as test_name"
        self.assertEqual(result, excepted)

    def test_aoti_cpp_wrapper_sources_use_npu_runtime_symbols(self):
        repo_root = Path(__file__).resolve().parents[2]
        cpp_wrapper_path = (
            repo_root / "torch_npu" / "_inductor" / "codegen" / "cpp_wrapper.py"
        )
        utils_npu_path = (
            repo_root
            / "torch_npu"
            / "csrc"
            / "inductor"
            / "aoti_runtime"
            / "utils_npu.h"
        )

        cpp_wrapper_source = cpp_wrapper_path.read_text()
        utils_npu_source = utils_npu_path.read_text()

        self.assertIn(
            "#include <torch_npu/csrc/inductor/aoti_runtime/utils_npu.h>",
            cpp_wrapper_source,
        )
        self.assertIn("AOTINpuGuard", utils_npu_source)
        self.assertIn("AOTINpuStreamGuard", utils_npu_source)
        self.assertNotIn("aoti_torch_register_npu_external_stream", utils_npu_source)
        self.assertNotIn("aoti_torch_unregister_npu_external_stream", utils_npu_source)

    def test_aoti_runtime_sources_normalize_npu_stream(self):
        repo_root = Path(__file__).resolve().parents[2]
        model_path = (
            repo_root / "torch_npu" / "csrc" / "inductor" / "aoti_runtime" / "model.h"
        )
        runner_path = (
            repo_root
            / "torch_npu"
            / "csrc"
            / "inductor"
            / "aoti_runner"
            / "model_container_runner_npu.cpp"
        )
        shim_path = (
            repo_root
            / "torch_npu"
            / "csrc"
            / "inductor"
            / "aoti_torch"
            / "shim_npu.cpp"
        )
        stream_path = (
            repo_root / "torch_npu" / "csrc" / "core" / "npu" / "NPUStream.cpp"
        )

        model_source = model_path.read_text()
        runner_source = runner_path.read_text()
        shim_source = shim_path.read_text()
        stream_source = stream_path.read_text()

        self.assertIn("normalize_run_stream", model_source)
        self.assertIn("aoti_torch_get_current_npu_stream", model_source)
        self.assertIn("AOT_INDUCTOR_USE_CACHING_ALLOCATOR", model_source)
        self.assertIn("aoti_torch_npu_caching_allocator_raw_alloc", model_source)
        self.assertIn("if (effective_stream_handle == nullptr)", runner_source)
        self.assertIn(
            "return run(inputs, reinterpret_cast<void*>(npu_stream.stream()));",
            runner_source,
        )
        self.assertIn(".stream()", shim_source)
        self.assertIn("at_npu::native::from_blob", shim_source)
        self.assertIn("aoti_torch_npu_caching_allocator_raw_alloc", shim_source)
        self.assertIn("getNPUStreamFromManagedAclrtStream", shim_source)
        self.assertIn(
            'TORCH_CHECK(ret_new_tensor != nullptr, "ret_new_tensor is nullptr")',
            shim_source,
        )
        self.assertIn(
            'TORCH_CHECK(ret_guard != nullptr, "ret_guard is nullptr")', shim_source
        )
        self.assertIn(
            'TORCH_CHECK(ret_ptr != nullptr, "ret_ptr is nullptr")', shim_source
        )
        self.assertNotIn("normalize_npu_device_index", shim_source)
        self.assertIn("secondary_streams[idx].stream == stream", stream_source)
        self.assertIn(
            "sync_launch_streams[idx][stream_idx].stream == stream", stream_source
        )
        self.assertIn("default_streams[idx].stream == stream", stream_source)
        self.assertIn(
            "npu_streams[priority][idx][stream_idx].stream == stream", stream_source
        )
        self.assertNotIn("tryGetNPUStreamFromAclrtStream", shim_source)
        self.assertNotIn("UseStreamResInCurrentThread", shim_source)
        self.assertNotIn("UnuseStreamResInCurrentThread", shim_source)
        self.assertNotIn("registered as an external NPU stream", shim_source)
        self.assertIn("do not support mkldnn on npu.", shim_source)


if __name__ == "__main__":
    run_tests()

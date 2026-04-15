from pathlib import Path
from torch_npu._inductor.npu_device import NewNPUDeviceOpOverrides
from torch_npu.testing.testcase import TestCase, run_tests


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
        self.assertIn("#include \"runtime/runtime/rt.h\"", result)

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
        cpp_wrapper_path = repo_root / "torch_npu" / "_inductor" / "codegen" / "cpp_wrapper.py"
        utils_npu_path = repo_root / "torch_npu" / "csrc" / "inductor" / "aoti_runtime" / "utils_npu.h"

        cpp_wrapper_source = cpp_wrapper_path.read_text()
        utils_npu_source = utils_npu_path.read_text()

        self.assertIn("#include <torch_npu/csrc/inductor/aoti_runtime/utils_npu.h>", cpp_wrapper_source)
        self.assertIn("AOTINpuGuard", utils_npu_source)
        self.assertIn("AOTINpuStreamGuard", utils_npu_source)

    def test_aoti_runtime_sources_normalize_npu_stream(self):
        repo_root = Path(__file__).resolve().parents[2]
        model_path = repo_root / "torch_npu" / "csrc" / "inductor" / "aoti_runtime" / "model.h"
        runner_path = repo_root / "torch_npu" / "csrc" / "inductor" / "aoti_runner" / "model_container_runner_npu.cpp"
        shim_path = repo_root / "torch_npu" / "csrc" / "inductor" / "aoti_torch" / "shim_npu.cpp"

        model_source = model_path.read_text()
        runner_source = runner_path.read_text()
        shim_source = shim_path.read_text()

        self.assertIn("normalize_run_stream", model_source)
        self.assertIn("aoti_torch_get_current_npu_stream", model_source)
        self.assertIn("AOT_INDUCTOR_USE_CACHING_ALLOCATOR", model_source)
        self.assertIn("aoti_torch_npu_caching_allocator_raw_alloc", model_source)
        self.assertIn("if (effective_stream_handle == nullptr)", runner_source)
        self.assertIn("return run(inputs, reinterpret_cast<void*>(npu_stream.stream(false)));", runner_source)
        self.assertIn(".stream(false)", shim_source)
        self.assertIn("aoti_torch_npu_caching_allocator_raw_alloc", shim_source)


if __name__ == "__main__":
    run_tests()

# Owner(s): ["module: unknown"]
import os
import shutil
import subprocess
from unittest.mock import MagicMock, patch

import torch_npu
import torch_npu.npu._sanitizer as sanitizer
import torch_npu.utils._npu_trace as npu_trace
from torch_npu.testing.testcase import run_tests, TestCase

import torch
import torch.utils.cpp_extension


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PYTORCH_INSTALL_PATH = os.path.dirname(os.path.realpath(torch.__file__))
PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.realpath(torch_npu.__file__))


class TestSanitizer(TestCase):
    def tearDown(self):
        if sanitizer.npu_sanitizer.dispatch is not None:
            try:
                sanitizer.npu_sanitizer.dispatch.__exit__(None, None, None)
            except Exception:
                pass
        sanitizer.npu_sanitizer.dispatch = None
        sanitizer.npu_sanitizer.event_handler = None
        sanitizer.npu_sanitizer.enabled = False

    def test_del_method_with_dispatch(self):
        mock_dispatch = MagicMock()
        sanitizer.npu_sanitizer.dispatch = mock_dispatch
        sanitizer.npu_sanitizer.__del__()
        mock_dispatch.__exit__.assert_called_once_with(None, None, None)

    def test_enable_kernel_check_no_debug_path(self):
        with patch.dict(os.environ, {}, clear=True):
            result = sanitizer.npu_sanitizer.enable_kernel_check()
            self.assertFalse(result)

    def test_enable_stream_check_mode(self):
        with patch.dict(os.environ, {}, clear=True):
            with (
                patch("torch.cuda._sanitizer.EventHandler"),
                patch(
                    "torch_npu.npu._stream_check.NPUSanitizerDispatchMode"
                ) as mock_dispach,
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_event_creation"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_event_deletion"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_event_record"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_event_wait"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_memory_allocation"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_memory_deallocation"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_stream_creation"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_device_synchronization"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_stream_synchronization"
                ),
                patch(
                    "torch_npu.utils._npu_trace.register_callback_for_npu_event_synchronization"
                ),
            ):
                mock_dispatch_instance = mock_dispach.return_value
                mock_dispatch_instance.__enter__.return_value = None
                sanitizer.npu_sanitizer.enable()
                self.assertTrue(sanitizer.npu_sanitizer.enable)
                self.assertEqual(
                    sanitizer.npu_sanitizer.mode, sanitizer.SanitizerMode.STREAM
                )


class TestSanitizerRegressionGuards(TestCase):
    """Regression guards for sanitizer integration issues."""

    def test_pluggable_allocator_traces_alloc_and_free(self):
        """Custom allocator must emit alloc/free traces, not only record_stream traces."""
        source_path = os.path.join(
            REPO_ROOT, "torch_npu", "csrc", "npu", "NPUPluggableAllocator.cpp"
        )
        with open(source_path, encoding="utf-8") as source_file:
            source = source_file.read()

        self.assertIn(
            "traceNpuMemoryAllocation",
            source,
            "NPUPluggableAllocator allocations must be visible to NPU Sanitizer",
        )
        self.assertIn(
            "traceNpuMemoryDeallocation",
            source,
            "NPUPluggableAllocator frees must trigger deferred record_stream checks",
        )

    def test_callback_registry_deduplicates_same_callback_name(self):
        """Repeated sanitizer setup should not accumulate duplicate callback entries."""
        registry = npu_trace.NPURecordStreamCallbacks
        original_callbacks = list(registry.callback_list)

        def callback(_data_ptr, _stream):
            pass

        try:
            registry.callback_list = []
            registry.add_callback(callback, "handle_record_stream")
            registry.add_callback(callback, "handle_record_stream")
            self.assertEqual(
                len(registry.callback_list),
                1,
                "CallbackRegistry should replace or skip duplicate callback names",
            )
        finally:
            registry.callback_list = original_callbacks


def setup_sanitizer():
    os.environ["TORCH_NPU_SANITIZER"] = "1"
    os.environ["TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM"] = "1"
    import torch_npu.npu._sanitizer as sanitizer

    sanitizer.npu_sanitizer.check_record_stream = True
    if not sanitizer.npu_sanitizer.enabled:
        sanitizer.npu_sanitizer.enable()


def get_event_handler():
    import torch_npu.npu._sanitizer as sanitizer

    return sanitizer.npu_sanitizer.event_handler


def create_build_path(build_directory):
    if os.path.exists(build_directory):
        shutil.rmtree(build_directory, ignore_errors=True)
    os.makedirs(build_directory, exist_ok=True)


def build_stub():
    build_stub_cmd = [
        "sh",
        os.path.join(REPO_ROOT, "third_party", "acl", "libs", "build_stub.sh"),
    ]
    if subprocess.call(build_stub_cmd) != 0:
        raise RuntimeError(f"Failed to build stub: {build_stub_cmd}")


class TestSanitizerPluggableAllocator(TestCase):
    """Run this file in isolation because changing allocator is process-global."""

    module = None
    build_directory = os.path.join("allocator", "build_sanitizer_pluggable")

    @classmethod
    def setUpClass(cls):
        build_stub()
        create_build_path(cls.build_directory)
        cann_lib_path = os.path.join(REPO_ROOT, "third_party", "acl", "libs")
        source_path = os.path.join(
            REPO_ROOT, "test", "cpp_extensions", "pluggable_allocator_extensions.cpp"
        )
        extra_include_paths = [
            os.path.join(REPO_ROOT, "test", "cpp_extensions"),
            os.path.join(PYTORCH_NPU_INSTALL_PATH, "include"),
        ]
        extra_ldflags = [
            "-lascendcl",
            f"-L{cann_lib_path}",
            "-lc10",
            f"-L{PYTORCH_INSTALL_PATH}",
        ]

        cls.module = torch.utils.cpp_extension.load(
            name="sanitizer_pluggable_allocator_extensions",
            sources=[source_path],
            extra_include_paths=extra_include_paths,
            extra_cflags=["-g"],
            extra_ldflags=extra_ldflags,
            build_directory=cls.build_directory,
            verbose=True,
        )

    def test_missing_record_stream_detected_with_pluggable_allocator(self):
        """A pluggable allocation must be tracked by sanitizer alloc/free callbacks."""
        os_path = os.path.join(
            self.build_directory, "sanitizer_pluggable_allocator_extensions.so"
        )
        allocator = torch_npu.npu.memory.NPUPluggableAllocator(
            os_path, "my_malloc", "my_free"
        )
        torch_npu.npu.memory.change_current_allocator(allocator)
        setup_sanitizer()

        x = torch.randn(100, device="npu")
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(
            len(warnings),
            0,
            "Missing record_stream should still be detected when using NPUPluggableAllocator",
        )


if __name__ == "__main__":
    run_tests()

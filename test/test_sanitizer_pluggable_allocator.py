# Owner(s): ["module: unknown"]
import os
import shutil
import subprocess

import torch
import torch.utils.cpp_extension

import torch_npu
from torch_npu.testing.testcase import run_tests, TestCase


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PYTORCH_INSTALL_PATH = os.path.dirname(os.path.realpath(torch.__file__))
PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.realpath(torch_npu.__file__))


def setup_sanitizer():
    os.environ["TORCH_NPU_SANITIZER"] = "1"
    import torch_npu.npu._sanitizer as sanitizer

    if not sanitizer.npu_sanitizer.enabled:
        sanitizer.npu_sanitizer.enable()


def get_event_handler():
    import torch_npu.npu._sanitizer as sanitizer

    return sanitizer.npu_sanitizer.event_handler


def create_build_path(build_directory):
    if os.path.exists(build_directory):
        shutil.rmtree(build_directory, ignore_errors=True)
    os.makedirs(build_directory, exist_ok=True)


def build_stub(base_dir):
    build_stub_cmd = [
        "sh",
        os.path.join(base_dir, "third_party/acl/libs/build_stub.sh"),
    ]
    if subprocess.call(build_stub_cmd) != 0:
        raise RuntimeError(f"Failed to build stub: {build_stub_cmd}")


class TestSanitizerPluggableAllocator(TestCase):
    """Run this file in isolation because changing allocator is process-global."""

    module = None
    build_directory = os.path.join("allocator", "build_sanitizer_pluggable")

    @classmethod
    def setUpClass(cls):
        BASE_DIR = os.path.abspath("./../")
        build_stub(BASE_DIR)
        create_build_path(cls.build_directory)
        CANN_LIB_PATH = os.path.join(BASE_DIR, "third_party/acl/libs")
        extra_ldflags = []
        extra_ldflags.append("-lascendcl")
        extra_ldflags.append(f"-L{CANN_LIB_PATH}")
        extra_ldflags.append("-lc10")
        extra_ldflags.append(f"-L{PYTORCH_INSTALL_PATH}")
        extra_include_paths = ["cpp_extensions"]
        extra_include_paths.append(os.path.join(PYTORCH_NPU_INSTALL_PATH, "include"))

        cls.module = torch.utils.cpp_extension.load(
            name="sanitizer_pluggable_allocator_extensions",
            sources=["cpp_extensions/pluggable_allocator_extensions.cpp"],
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

    def test_pluggable_allocator_traces_erase_stream(self):
        """NPUPluggableAllocator eraseStream should be visible to NPU Sanitizer."""
        source_path = os.path.join(
            REPO_ROOT, "torch_npu", "csrc", "npu", "NPUPluggableAllocator.cpp"
        )
        with open(source_path, encoding="utf-8") as source_file:
            source = source_file.read()

        self.assertIn(
            "traceNpuEraseStream",
            source,
            "NPUPluggableAllocator eraseStream should be visible to NPU Sanitizer "
            "when custom allocator participates in multi-stream reuse.",
        )


if __name__ == "__main__":
    run_tests()

# Owner(s): ["module: tests"]

import importlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_PACKAGES_DIR = REPO_ROOT / "build" / "packages"

# Avoid backend autoload importing the source-tree torch_npu package before
# torch is fully initialized. Prefer the freshly built package output when it
# exists, and otherwise fall back to the installed package.
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
for path in ("", str(REPO_ROOT)):
    while path in sys.path:
        sys.path.remove(path)
if BUILD_PACKAGES_DIR.exists():
    sys.path.insert(0, str(BUILD_PACKAGES_DIR))

import torch_npu
from torch_npu.testing.testcase import run_tests, TestCase

import torch
import torch.utils.cpp_extension


CPP_EXTENSIONS_DIR = REPO_ROOT / "test" / "cpp_extensions"
BUILD_DIRECTORY = CPP_EXTENSIONS_DIR / "build" / "npu_aoti_runner_extension"
EXTENSION_SOURCE = CPP_EXTENSIONS_DIR / "npu_aoti_runner_extension.cpp"
RUNNER_SOURCE = (
    REPO_ROOT
    / "torch_npu"
    / "csrc"
    / "inductor"
    / "aoti_runner"
    / "model_container_runner_npu.cpp"
)
PROXY_EXECUTOR_SOURCE = (
    REPO_ROOT
    / "torch_npu"
    / "csrc"
    / "inductor"
    / "aoti_torch"
    / "oss_proxy_executor.cpp"
)
PROXY_EXECUTOR_NPU_SOURCE = (
    REPO_ROOT
    / "torch_npu"
    / "csrc"
    / "inductor"
    / "aoti_torch"
    / "oss_proxy_executor_npu.cpp"
)
EXTENSION_NAME = "npu_aoti_runner_extension"


def _torch_npu_include_paths():
    torch_npu_dir = Path(torch_npu.__file__).resolve().parent
    include_root = torch_npu_dir / "include"
    return [
        str(REPO_ROOT),
        str(CPP_EXTENSIONS_DIR),
        str(REPO_ROOT / "third_party" / "nlohmann" / "include"),
        str(include_root),
        str(include_root / "third_party" / "acl" / "inc"),
        str(include_root / "third_party" / "hccl" / "inc"),
    ]


def _build_pythonpath_for_subprocess():
    parts = []
    if BUILD_PACKAGES_DIR.exists():
        parts.append(str(BUILD_PACKAGES_DIR))
    existing = os.environ.get("PYTHONPATH")
    if existing:
        parts.append(existing)
    return os.pathsep.join(parts)


def _load_npu_aoti_runner_extension_without_ninja():
    setup_path = BUILD_DIRECTORY / "setup.py"
    setup_contents = textwrap.dedent(
        f"""\
        from setuptools import setup
        from torch.utils.cpp_extension import BuildExtension
        from torch_npu.utils.cpp_extension import NpuExtension

        setup(
            name={EXTENSION_NAME!r},
            ext_modules=[
                NpuExtension(
                    name={EXTENSION_NAME!r},
                    sources={
            [
                str(EXTENSION_SOURCE),
                str(RUNNER_SOURCE),
                str(PROXY_EXECUTOR_SOURCE),
                str(PROXY_EXECUTOR_NPU_SOURCE),
            ]!r
        },
                    include_dirs={_torch_npu_include_paths()!r},
                    extra_compile_args={["-O0", "-g"]!r},
                    extra_link_args={_extra_ldflags()!r},
                )
            ],
            cmdclass={{"build_ext": BuildExtension.with_options(use_ninja=False)}},
        )
        """
    )
    setup_path.write_text(setup_contents)

    env = os.environ.copy()
    pythonpath = _build_pythonpath_for_subprocess()
    if pythonpath:
        env["PYTHONPATH"] = pythonpath

    subprocess.run(
        [sys.executable, str(setup_path), "build_ext", "--inplace"],
        cwd=str(BUILD_DIRECTORY),
        check=True,
        env=env,
    )

    sys.path.insert(0, str(BUILD_DIRECTORY))
    sys.modules.pop(EXTENSION_NAME, None)
    importlib.invalidate_caches()
    return importlib.import_module(EXTENSION_NAME)


def _extra_ldflags():
    torch_npu_dir = Path(torch_npu.__file__).resolve().parent
    torch_npu_lib_dir = torch_npu_dir / "lib"
    extra_ldflags = []
    if torch_npu_lib_dir.exists():
        extra_ldflags.extend(
            [
                f"-L{torch_npu_lib_dir}",
                f"-Wl,-rpath,{torch_npu_lib_dir}",
                "-ltorch_npu",
            ]
        )
    return extra_ldflags


def load_npu_aoti_runner_extension():
    BUILD_DIRECTORY.mkdir(parents=True, exist_ok=True)

    try:
        return torch.utils.cpp_extension.load(
            name=EXTENSION_NAME,
            sources=[
                str(EXTENSION_SOURCE),
                str(RUNNER_SOURCE),
                str(PROXY_EXECUTOR_SOURCE),
                str(PROXY_EXECUTOR_NPU_SOURCE),
            ],
            extra_include_paths=_torch_npu_include_paths(),
            extra_cflags=["-O0", "-g"],
            extra_ldflags=_extra_ldflags(),
            build_directory=str(BUILD_DIRECTORY),
            verbose=False,
        )
    except RuntimeError as err:
        if "Ninja is required" not in str(err):
            raise
        return _load_npu_aoti_runner_extension_without_ninja()


class TestNpuAOTIRunner(TestCase):
    module = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.npu.is_available():
            raise RuntimeError("test_npu_aoti_runner requires an available NPU")
        cls.module = load_npu_aoti_runner_extension()

    def test_runner_uses_explicit_npu_stream(self):
        device_index = 0
        x = torch.randn(8, device=f"npu:{device_index}", dtype=torch.float32)

        with torch.npu.device(device_index):
            before_stream = torch.npu.current_stream().npu_stream
            explicit_stream = torch.npu.Stream()
            self.assertNotEqual(before_stream, explicit_stream.npu_stream)
            observed_stream = self.module.run_runner_with_explicit_npu_stream(
                self.module.__file__,
                x,
                explicit_stream.stream_id,
                explicit_stream.device_index,
            )
            after_stream = torch.npu.current_stream().npu_stream

        self.assertEqual(observed_stream, explicit_stream.npu_stream)
        self.assertEqual(before_stream, after_stream)

    def test_runner_null_stream_uses_current_npu_stream(self):
        device_index = 0
        x = torch.randn(8, device=f"npu:{device_index}", dtype=torch.float32)

        with torch.npu.device(device_index):
            current_stream = torch.npu.Stream()
            with torch.npu.stream(current_stream):
                before_stream = torch.npu.current_stream().npu_stream
                observed_stream = self.module.run_runner_with_null_stream(
                    self.module.__file__,
                    x,
                )
                after_stream = torch.npu.current_stream().npu_stream

        self.assertEqual(before_stream, current_stream.npu_stream)
        self.assertEqual(observed_stream, current_stream.npu_stream)
        self.assertEqual(after_stream, current_stream.npu_stream)


if __name__ == "__main__":
    run_tests()

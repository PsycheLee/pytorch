"""
PBT test environment for torch_npu pure-Python functions.
Stubs torch_npu and torch_npu._C to allow testing without NPU hardware.
Uses importlib to load target modules directly, bypassing __init__.py.
"""
import importlib.util
import sys
import types
import pytest
from hypothesis import settings, Verbosity

# ─── Step 1: Build stubs for torch_npu dependency chain ───

# Stub: torch_npu
_stub_torch_npu = types.ModuleType("torch_npu")
_stub_torch_npu._C = types.ModuleType("torch_npu._C")
_stub_torch_npu._C._npu_getLocalDevice = lambda: -1
_stub_torch_npu._C._npu_setOption = lambda x: None
sys.modules["torch_npu"] = _stub_torch_npu
sys.modules["torch_npu._C"] = _stub_torch_npu._C

# Stub: torch
_stub_torch = types.ModuleType("torch")
_stub_torch.distributed = types.ModuleType("torch.distributed")
sys.modules["torch"] = _stub_torch
sys.modules["torch.distributed"] = _stub_torch.distributed

# Stub: torch_npu.utils
_stub_utils = types.ModuleType("torch_npu.utils")
sys.modules["torch_npu.utils"] = _stub_utils

# Stub: torch_npu.utils.utils (for _is_interactive_command_line)
_stub_utils_utils = types.ModuleType("torch_npu.utils.utils")
_stub_utils_utils._is_interactive_command_line = lambda: False
sys.modules["torch_npu.utils.utils"] = _stub_utils_utils

# Stub: torch_npu.utils._should_print_warning
def _should_print_warning():
    return True
_stub_utils._should_print_warning = _should_print_warning

# ─── Step 2: Load target modules directly ───

def _load_directly(module_name, file_path):
    """Load a module by file path, bypassing __init__.py."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

import os
_repo_root = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)

# Load _error_code first (dependency of both targets)
_error_code = _load_directly(
    "torch_npu.utils._error_code",
    os.path.join(_repo_root, "torch_npu", "utils", "_error_code.py")
)

# Expose pta_error and prof_error for other modules
_stub_utils.pta_error = _error_code.pta_error
_stub_utils.prof_error = _error_code.prof_error
_stub_utils.ErrCode = _error_code.ErrCode

# Load _constant (contains convert_ns2us_str, convert_us2ns, etc.)
_constant = _load_directly(
    "torch_npu.profiler.analysis.prof_common_func._constant",
    os.path.join(_repo_root, "torch_npu", "profiler", "analysis",
                 "prof_common_func", "_constant.py")
)

# Load _path_manager (contains PathManager)
_path_manager = _load_directly(
    "torch_npu.utils._path_manager",
    os.path.join(_repo_root, "torch_npu", "utils", "_path_manager.py")
)

# ─── Step 3: Register Hypothesis profiles ───

settings.register_profile("CI", max_examples=2000, deadline=None)
settings.register_profile("dev", max_examples=200, deadline=None)
settings.register_profile("fast", max_examples=50, deadline=None)

# Default to dev profile
settings.load_profile("dev")

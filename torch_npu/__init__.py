__all__ = ["HiFloat8Tensor", "erase_stream", "matmul_checksum"]

import os


# Disable autoloading before running 'import torch' to avoid circular dependencies
ORG_AUTOLOAD = os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["TORCH_WARM_POOL"] = "0"

import torch

# Import-time env access logging patch. Keep early to capture initialization-time getenv.
import torch_npu.utils.patch_getenv
from torch_npu._init.core._exports import export_all
from torch_npu._init.core.module_loader import ModuleLoader
from torch_npu._init.core.optional_features import OptionalFeatureManager
from torch_npu._init.core.runtime_lifecycle import RuntimeLifecycleManager
from torch_npu._init.patches.patch_manager import PatchManager
from torch_npu._init.registry.registry_manager import RegistryManager
from torch_npu.version import __version__ as __version__


def _check_device_conflict():
    acc = torch._C._get_accelerator()
    if acc.type not in ("cpu", "npu"):
        import time

        # torch_npu.utils._error_code.ErrCode.NOT_SUPPORT
        error_code = "ERR00007"
        error_code_msg = "feature not supported"
        submodule_name = "PTA"
        raise RuntimeError(
            f"Two accelerators cannot be used at the same time "
            f"in PyTorch: npu and {acc.type}. You can install "
            f"the cpu version of PyTorch to use your npu device, "
            f"or use the {acc.type} device with "
            f"'export TORCH_DEVICE_BACKEND_AUTOLOAD=0'.\n"
            f"[ERROR] {time.strftime('%Y-%m-%d-%H:%M:%S', time.localtime())} "
            f"(PID:{os.getpid()}, Device:-1, RankID:-1) "
            f"{error_code} {submodule_name} {error_code_msg}"
        )


def _initialize():
    # 1. pre-init checks
    _check_device_conflict()

    # 2. core modules: _C children + runtime support
    ModuleLoader.run()

    # 3. backend and framework integration registration
    RegistryManager.run()

    # 4. public API export
    export_all(globals(), __all__)

    # 5. apply patches
    PatchManager.run()

    # 6. optional runtime features
    OptionalFeatureManager.run()

    # 7. final extension barrier and shutdown hook
    RuntimeLifecycleManager.run()


_initialize()


# This function is an entrypoint called by PyTorch
# when running 'import torch'. There is no need to do anything.
def _autoload():
    # We should restore this switch as sub processes need to inherit its value
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = ORG_AUTOLOAD

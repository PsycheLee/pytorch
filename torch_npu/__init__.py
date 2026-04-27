__all__ = ["HiFloat8Tensor", "erase_stream", "matmul_checksum"]

if __all__ != sorted(__all__):
    raise AssertionError("__all__ must be kept sorted")

import os

# Disable autoloading before running 'import torch' to avoid circular dependencies
ORG_AUTOLOAD = os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["TORCH_WARM_POOL"] = "0"

from torch_npu._internal.core.pre_init import PreInitChecker
from torch_npu._internal.core.module_loader import ModuleLoader
from torch_npu._internal.registry.registry_manager import RegistryManager
from torch_npu._internal.core._exports import export_all
from torch_npu._internal.patches.patch_manager import PatchManager
from torch_npu._internal.core.optional_features import OptionalFeatureManager
from torch_npu.version import __version__ as __version__

# Import-time env access logging patch. Keep early to capture initialization-time getenv.
import torch_npu.utils.patch_getenv


def _initialize():
    # 1. pre-init checks
    PreInitChecker.check()

    # 2. core modules: _C children + runtime support
    ModuleLoader.load_core_modules()

    # 3. Python registration modules imported for side effects
    ModuleLoader.load_registration_modules()

    # 4. backend and framework integration registration
    RegistryManager.register_all()

    # 5. public API export
    export_all(globals(), __all__)

    # 6. apply patches
    PatchManager.apply_all_registered_patches()
    PatchManager.patch_excepthook()

    # 7. final extension barrier, this must be placed at the end
    ModuleLoader.finalize_extension()

    # 8. optional runtime features
    OptionalFeatureManager.enable_optional_func()

    # 9. shutdown hook
    ModuleLoader.register_shutdown()


_initialize()


# This function is an entrypoint called by PyTorch
# when running 'import torch'. There is no need to do anything.
def _autoload():
    # We should restore this switch as sub processes need to inherit its value
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = ORG_AUTOLOAD

__all__ = ["erase_stream", "matmul_checksum", "HiFloat8Tensor"]

import os
import warnings

# Disable autoloading before running 'import torch' to avoid circular dependencies
ORG_AUTOLOAD = os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["TORCH_WARM_POOL"] = "0"


def _autoload():
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = ORG_AUTOLOAD


from torch_npu._internal._init_state import (
    BOOTSTRAP,
    PRE_INIT,
    CORE_IMPORTS,
    PRE_EXTENSION_REGISTRATION,
    EXTENSION_INIT,
    POST_EXTENSION_REGISTRATION,
    RUNTIME_OPTIONAL,
    SHUTDOWN,
    set_current_barrier,
    mark_extension_initialized,
    mark_distributed_initialized,
)

from torch_npu._internal.core.environment import (
    is_sanitizer_enabled,
    get_transfer_to_npu_mode,
    set_interactive_task_queue_default,
)

# ------------------------------------------------------------------------------
# 1) bootstrap
# ------------------------------------------------------------------------------
set_current_barrier(BOOTSTRAP)

import torch
from torch.utils.checkpoint import DefaultDeviceType

# ------------------------------------------------------------------------------
# 2) pre-init checks
# ------------------------------------------------------------------------------
from torch_npu._internal.core.pre_init import (
    check_device_conflict,
    check_npu_import,
)

set_current_barrier(PRE_INIT)
check_device_conflict()

# ------------------------------------------------------------------------------
# 3) import core runtime-related modules
# ------------------------------------------------------------------------------
set_current_barrier(CORE_IMPORTS)

import torch_npu._C as _C

from torch_npu._internal.core.module_loader import (
    initialize_c_extension_children,
    initialize_runtime_subsystems,
    initialize_profiler_if_needed,
    initialize_distributed_if_needed,
    run_post_extension_hooks,
    register_shutdown_hook,
)

from torch_npu._internal.core.validator import (
    validate_c_extension_children_ready,
    validate_pre_extension_state,
    validate_post_extension_state,
    validate_distributed_ready,
)

# ------------------------------------------------------------------------------
# 4) unified bootstrap for _C child submodules
# ------------------------------------------------------------------------------
initialize_c_extension_children()

# children needed by following Python imports
validate_c_extension_children_ready(
    required_children=[
        "_cd",
        "_afd",
        "_logging",
        "_flops_count",
        "_profiler",
        "_distributed_c10d",
    ]
)

# ------------------------------------------------------------------------------
# 5) imports that rely on _C / _C child submodules
# ------------------------------------------------------------------------------
import torch_npu.npu.amp
import torch_npu.npu.aclnn
import torch_npu.optim
import torch_npu.dynamo as dynamo
import torch_npu._logging as npu_logging
import torch_npu._afd as afd
import torch_npu.distributed as npu_distributed
import torch_npu.asd as asd
import torch_npu.utils.patch_getenv

from torch_npu.asd import matmul_checksum
from torch_npu.npu.utils import _erase_stream as erase_stream
from torch_npu.utils.hif8_tensor import _HiFloat8Tensor as HiFloat8Tensor
from torch_npu.utils.exposed_api import public_npu_functions
from torch_npu.utils._error_code import ErrCode, pta_error, _except_handler
from torch_npu.utils.utils import _is_interactive_command_line
from torch_npu.utils.npu_intercept import _cann_package_check
from torch_npu._internal.core._exports import export_public_ops, export_dtype_symbols
from torch_npu.version import __version__ as __version__
from torch_npu import _op_plugin_docs

del _op_plugin_docs

# ------------------------------------------------------------------------------
# 6) import registration / patch helpers
# ------------------------------------------------------------------------------
from torch_npu._internal.registry.backend import register_privateuse1_backend
from torch_npu._internal.registry.distributed import register_distributed_backend_for_npu
from torch_npu._internal.registry.dynamo import (
    register_dynamo_backends,
    register_dynamo_device_interface,
)

from torch_npu._internal.patches.patch_manager import apply_all_patches

# ------------------------------------------------------------------------------
# 7) pre-extension registration / initialization
# ------------------------------------------------------------------------------
set_current_barrier(PRE_EXTENSION_REGISTRATION)

register_privateuse1_backend()

if hasattr(_C, "_npu_init"):
    _C._npu_init()

# check_npu_import is a probe-import, so keep it after _C and torch.npu are ready
check_npu_import()

_cann_package_check()

register_dynamo_backends()
register_dynamo_device_interface()

initialize_runtime_subsystems()
apply_all_patches()
asd.apply_asd_patch()
_except_handler.patch_excepthook()

validate_pre_extension_state()

# ------------------------------------------------------------------------------
# 8) export torch.ops.npu into torch_npu / torch wrappers
# ------------------------------------------------------------------------------
export_public_ops(globals(), public_npu_functions, __all__)
export_dtype_symbols()

# ------------------------------------------------------------------------------
# 9) C extension finalization barrier
# ------------------------------------------------------------------------------
set_current_barrier(EXTENSION_INIT)

_C._initExtension()
mark_extension_initialized()

validate_post_extension_state()

# ------------------------------------------------------------------------------
# 10) post-extension registration
# ------------------------------------------------------------------------------
set_current_barrier(POST_EXTENSION_REGISTRATION)

register_distributed_backend_for_npu()
initialize_distributed_if_needed()
mark_distributed_initialized()

validate_distributed_ready()

# profiler runtime init must happen after _initExtension()
initialize_profiler_if_needed()

DefaultDeviceType.set_device_type("npu")
del DefaultDeviceType

run_post_extension_hooks()

# ------------------------------------------------------------------------------
# 11) optional runtime features
# ------------------------------------------------------------------------------
set_current_barrier(RUNTIME_OPTIONAL)

if is_sanitizer_enabled():
    import torch_npu.npu._sanitizer as csan
    csan.enable_npu_sanitizer()

if _is_interactive_command_line():
    set_interactive_task_queue_default()
    warnings.warn(
        "On the interactive interface, the value of TASK_QUEUE_ENABLE is set to 0 by default. "
        "Do not set it to 1 to prevent some unknown errors"
    )

_transfer_to_npu_env = get_transfer_to_npu_mode()
if _transfer_to_npu_env == "1":
    from torch_npu.contrib import transfer_to_npu
elif _transfer_to_npu_env != "0":
    raise ValueError(
        f"Invalid value for TORCH_TRANSFER_TO_NPU: {_transfer_to_npu_env}. Only '0' or '1' is supported."
    )

# ------------------------------------------------------------------------------
# 12) shutdown registration
# ------------------------------------------------------------------------------
set_current_barrier(SHUTDOWN)
register_shutdown_hook()

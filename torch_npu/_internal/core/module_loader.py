import atexit
import importlib
import inspect
import sys

import torch_npu
from torch_npu._internal.core.state import _STATE
from torch_npu._internal.core.validator import validate_c_extension_children_ready, validate_c_extension_state


_C_EXTENSION_CHILDREN_INITIALIZED = False


def _register_c_extension_submodules(module, memo=None):
    """
    Mirror torch/__init__.py behavior:
    expose nested extension modules, e.g. torch_npu._C._distributed_c10d,
    through sys.modules so that Python import machinery can resolve them.
    """
    if memo is None:
        memo = set()
    if module in memo:
        return
    memo.add(module)

    module_name = module.__name__
    for name in dir(module):
        member = getattr(module, name)
        member_name = getattr(member, "__name__", "")
        if inspect.ismodule(member) and member_name.startswith(module_name):
            sys.modules.setdefault(member_name, member)
            _register_c_extension_submodules(member, memo)


def _create_child_once(_C, child_attr: str, init_method: str):
    if hasattr(_C, child_attr):
        return
    fn = getattr(_C, init_method, None)
    if callable(fn):
        fn()


def initialize_c_extension_children():
    """
    Create and expose torch_npu._C child submodules.
    Every child submodule should be created here exactly once.
    Business Python modules must only consume them, not create them.
    """
    global _C_EXTENSION_CHILDREN_INITIALIZED

    if _C_EXTENSION_CHILDREN_INITIALIZED:
        return

    import torch_npu._C as _C # ensure torch_npu._C is imported

    # Fixed order for child-module creation.
    _create_child_once(_C, "_profiler", "_profiler_init")
    _create_child_once(_C, "_distributed_c10d", "_c10d_npu_init")
    _create_child_once(_C, "_cd", "_cd_init")
    _create_child_once(_C, "_logging", "_logging_init")
    _create_child_once(_C, "_flops_count", "_flops_count_init")

    # Optional RPC child, only if built.
    _create_child_once(_C, "_distributed_rpc", "_rpc_npu_init")

    _register_c_extension_submodules(_C)
    _C_EXTENSION_CHILDREN_INITIALIZED = True


def initialize_logging_if_needed():
    """
    Initialize logging runtime after _C._logging is ready.
    """
    if not hasattr(torch_npu._C, "_logging"):
        raise RuntimeError("torch_npu._C._logging is not initialized")

    from torch_npu._logging._internal import (
        _logging_patch, _add_logging_module, 
        _update_log_state_from_env
    )

    if _STATE.logging_initialized:
        _update_log_state_from_env()
        return
    
    _logging_patch()
    _add_logging_module()
    _update_log_state_from_env()
    _STATE.logging_initialized = True


def initialize_profiler_if_needed():
    """
    Initialize profiler by enabling non-intrusive profiling hooks after _C._profiler is ready.
    """
    if _STATE.profiler_initialized:
        return

    if not hasattr(torch_npu._C, "_profiler"):
        raise RuntimeError("torch_npu._C._profiler is not initialized")

    from torch_npu.profiler._non_intrusive_profile import _NonIntrusiveProfile

    _NonIntrusiveProfile.init()
    _STATE.profiler_initialized = True


def initialize_rendezvous_if_needed():
    """
    Initialize rendezvous after distributed C-extension support is ready.
    """
    if _STATE.distributed_initialized:
        return

    from torch_npu.distributed import is_available, rendezvous
    from torch_npu.utils._error_code import ErrCode, dist_error

    if is_available() and not hasattr(torch_npu._C, "_distributed_c10d"):
        raise RuntimeError(
            "torch_npu._C._distributed_c10d is not initialized"
            + dist_error(ErrCode.INTERNAL)
        )

    rendezvous._rendezvous_init()
    _STATE.distributed_initialized = True


def _npu_shutdown():
    """
    NPU exit, need to synchronize devices
    """
    from torch_npu.utils._error_code import _except_handler
    import torch_npu.asd as asd

    success = torch_npu._C._npu_shutdown_synchronize()
    torch_npu.distributed.distributed_c10d._destructor_process_group()
    torch_npu._C._npu_shutdown(success)
    _except_handler.handle_exception()

    if hasattr(asd, "cleanup_asd"):
        asd.cleanup_asd()

    if torch_npu.npu.aclnn._use_static_aclnn_kernel:
        from torch_npu._inductor.npu_static_kernel import uninstall_static_kernel
        uninstall_static_kernel()


def register_shutdown_hook():
    atexit.register(_npu_shutdown)


class ModuleLoader:
    REQUIRED_C_EXTENSION_CHILDREN = [
        "_cd",
        "_logging",
        "_flops_count",
        "_profiler",
        "_distributed_c10d",
    ]

    @staticmethod
    def load_core_modules():
        """
        Load torch_npu core modules.

        Includes:
        1. C extension child modules creation and exposure.
        2. Python runtime core support initialization:
           logging / profiler / distributed runtime.

        Dependency:
        - Runtime support must run after _C child modules are ready.
        """
        initialize_c_extension_children()
        validate_c_extension_children_ready(required_children=ModuleLoader.REQUIRED_C_EXTENSION_CHILDREN)

        # Do not hide these in another wrapper. Keep dependencies explicit.
        initialize_logging_if_needed()
        initialize_profiler_if_needed()
        initialize_rendezvous_if_needed()

    @staticmethod
    def load_registration_modules():
        """
        Import Python modules that rely on import-time side effects or old top-level submodule availability.

        Dependency:
        - Must run after load_core_modules().
        - _C child modules must already be ready.

        Includes:
        - ACLNN backend config module
        - old-compatible submodule imports: torch_npu.optim, torch_npu._afd
        - AFD op bindings: torch.ops.npu.<afd_op> -> torch_npu._afd.<afd_op>
        - custom ops import
        - op-plugin registration / meta registration / generated docs side effects
        """
        if _STATE.side_effect_submodule_initialized:
            return

        import torch_npu.npu.aclnn  # noqa: F401
        import torch_npu.optim  # noqa: F401
        import torch_npu._afd  # noqa: F401
        from torch_npu.utils._afd_ops import initialize_afd_bindings
        from torch_npu.utils import custom_ops  # noqa: F401

        import torch_npu.op_plugin
        from torch_npu.op_plugin.meta import _meta_registrations
        importlib.import_module("torch_npu._op_plugin_docs")
        if hasattr(torch_npu, "_op_plugin_docs"):
            delattr(torch_npu, "_op_plugin_docs")

        initialize_afd_bindings()
        _STATE.side_effect_submodule_initialized = True


    @staticmethod
    def finalize_extension():
        """
        Final C++ extension binding barrier.

        This should be kept near the end of torch_npu initialization.
        """
        torch_npu._C._initExtension()
        _STATE.extension_initialized = True
        validate_c_extension_state()


    @staticmethod
    def register_shutdown():
        # register npu shutdown hook on exit
        register_shutdown_hook()

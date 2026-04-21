import atexit
import inspect
import sys


_C_SUBMODULES_INITIALIZED = False
_UTILS_RUNTIME_INITIALIZED = False


def _register_c_extension_submodules(module, memo=None):
    """
    Mirror torch/__init__.py behavior:
    expose nested extension modules (e.g. torch_npu._C._distributed_c10d)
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


def _call_if_exists(obj, name: str):
    fn = getattr(obj, name, None)
    if callable(fn):
        fn()
        return True
    return False


def initialize_c_submodules_if_needed(force: bool = False):
    """
    Explicitly create _C child submodules before Python imports that depend on them.

    Based on csrc code:
      - npu/Module.cpp            -> _npu_init
      - distributed/Init.cpp      -> _c10d_npu_init   -> def_submodule("_distributed_c10d", ...)
      - distributed/rpc/init.cpp  -> _rpc_npu_init    -> def_submodule("_distributed_rpc", ...)
      - profiler/init.cpp         -> _profiler_init   -> def_submodule("_profiler", ...)
      - afd/Init.cpp              -> _afd_init        -> def_submodule("_afd", ...)
      - custom_dtype/Init.cpp     -> _cd_init         -> def_submodule("_cd", ...)
      - flopcount/Init.cpp        -> _flops_count_init-> def_submodule("_flops_count", ...)
      - logging/Init.cpp          -> _logging_init    -> def_submodule("_logging", ...)
    """
    global _C_SUBMODULES_INITIALIZED

    if _C_SUBMODULES_INITIALIZED and not force:
        return

    import torch_npu
    _C = torch_npu._C

    # 2) child submodules explicitly created in csrc
    # _call_if_exists(_C, "_c10d_npu_init")
    # _call_if_exists(_C, "_rpc_npu_init")       # USE_RPC_FRAMEWORK only; harmless if absent
    # _call_if_exists(_C, "_afd_init")
    # _call_if_exists(_C, "_cd_init")
    # _call_if_exists(_C, "_flops_count_init")
    # _call_if_exists(_C, "_logging_init")
    _call_if_exists(_C, "_profiler_init")

    # 3) Make extension children visible to Python import machinery.
    _register_c_extension_submodules(_C)

    _C_SUBMODULES_INITIALIZED = True


def initialize_utils_runtime_if_needed(force: bool = False):
    """
    Keep the 'utils runtime initialized' state, but actual _flops_count submodule
    creation is already handled by initialize_c_submodules_if_needed().

    This function preserves the explicit phase hook in the refactored flow without
    duplicating submodule creation.
    """
    global _UTILS_RUNTIME_INITIALIZED

    if _UTILS_RUNTIME_INITIALIZED and not force:
        return

    import torch_npu
    from torch_npu.utils._error_code import ErrCode, pta_error

    # Defensive fallback: if for some reason _flops_count submodule was not created
    # in initialize_c_submodules_if_needed(), try once here.
    if not hasattr(torch_npu._C, "_flops_count"):
        if not torch_npu._C._flops_count_init():
            raise RuntimeError("flopcount initialization failed" + pta_error(ErrCode.UNAVAIL))
        _register_c_extension_submodules(torch_npu._C)

    _UTILS_RUNTIME_INITIALIZED = True


def initialize_logging_if_needed():
    import torch_npu._logging as npu_logging

    if hasattr(npu_logging, "initialize_logging"):
        npu_logging.initialize_logging()


def initialize_profiler_if_needed(force: bool = False):
    """
    Must be called after initialize_c_submodules_if_needed(), because
    torch_npu.profiler depends on torch_npu._C._profiler existing.
    """
    import torch_npu.profiler as profiler

    if hasattr(profiler, "initialize_profiler"):
        profiler.initialize_profiler(force=force)


def initialize_dynamo_if_needed():
    import torch_npu.dynamo as dynamo

    if hasattr(dynamo, "register_backends"):
        dynamo.register_backends()


def initialize_distributed_if_needed():
    import torch_npu.distributed as npu_distributed

    if hasattr(npu_distributed, "initialize_distributed"):
        npu_distributed.initialize_distributed()


def initialize_afd_if_needed():
    import torch_npu._afd as afd

    if hasattr(afd, "initialize_afd_bindings"):
        afd.initialize_afd_bindings()


def initialize_custom_ops_if_needed():
    """
    Keep old behavior: importing these modules is itself the registration step.
    Old code did:
        import torch_npu.utils._afd_ops
        import torch_npu.utils.custom_ops
    """
    import torch_npu.utils._afd_ops  # noqa: F401
    import torch_npu.utils.custom_ops  # noqa: F401


def run_post_extension_hooks():
    from torch_npu.distributed.rpc.backend_registry import _rpc_backend_registry
    from torch_npu.utils.dtensor import _register_ops_under_dtensor_rules
    from torch_npu.utils._inductor import _inductor_register_device_op_overrides
    import torch_npu.dynamo as dynamo

    _rpc_backend_registry()
    _register_ops_under_dtensor_rules()
    _inductor_register_device_op_overrides()

    if hasattr(dynamo, "patch_trace_rules"):
        dynamo.patch_trace_rules()


def _npu_shutdown():
    import torch_npu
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

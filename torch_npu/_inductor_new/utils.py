"""
Utility patches for NPU inductor backend.

These patches modify PyTorch inductor internals to support NPU device.
"""

import functools
import os
from typing import Callable


def patch_is_gpu() -> None:
    """
    Add 'npu' to GPU_TYPES so NPU is treated as a GPU-type device.

    This affects code paths that check is_gpu() for decisions like:
    - Template selection (triton/catlass)
    - Autotuning backend selection
    - Memory allocation strategies
    """
    from torch._inductor.utils import GPU_TYPES, get_gpu_type
    if 'npu' not in GPU_TYPES:
        GPU_TYPES.append('npu')
    # Clear the cache so get_gpu_type() re-evaluates with the new GPU_TYPES
    get_gpu_type.cache_clear()


def patch_has_triton() -> None:
    """
    Register NPU as a triton-supported device.

    Modifies torch.utils._triton.has_triton and torch._inductor.scheduler.has_triton
    to recognize NPU as a device that supports triton kernels.
    """
    from torch.utils._triton import has_triton_package

    @functools.lru_cache(None)
    def has_triton() -> bool:
        if not has_triton_package():
            return False

        from torch._dynamo.device_interface import get_interface_for_device

        def _return_true(device_interface) -> bool:
            return True

        def cpu_extra_check(device_interface) -> bool:
            import triton.backends
            return "cpu" in triton.backends.backends

        triton_supported_devices: dict[str, Callable] = {
            "cuda": lambda di: True,
            "xpu": _return_true,
            "cpu": cpu_extra_check,
            "npu": _return_true,
        }

        for device, extra_check in triton_supported_devices.items():
            device_interface = get_interface_for_device(device)
            if device_interface.is_available() and extra_check(device_interface):
                return True
        return False

    import torch.utils._triton
    import torch._inductor.scheduler

    torch.utils._triton.has_triton = has_triton
    torch._inductor.scheduler.has_triton = has_triton


def patch_has_triton_package() -> None:
    """
    Patch has_triton_package to handle triton 3.5+ compatibility.

    The original has_triton_package expects triton_key from triton.compiler.compiler,
    but triton 3.5+ doesn't have this function. We need to ensure triton_key exists
    before checking has_triton_package.
    """
    from triton.compiler import compiler
    import triton

    # Add triton_key if it doesn't exist
    if not hasattr(compiler, 'triton_key'):
        def triton_key():
            """Fallback triton_key function for triton 3.5+."""
            return triton.__version__

        compiler.triton_key = triton_key

    # Now patch has_triton_package to return True
    import torch.utils._triton

    @functools.lru_cache(None)
    def has_triton_package_patched() -> bool:
        try:
            from triton.compiler.compiler import triton_key
            return triton_key is not None
        except ImportError:
            return False
        except RuntimeError:
            return False

    # Clear the cache so it re-evaluates
    torch.utils._triton.has_triton_package = has_triton_package_patched


def patch_tuning_process() -> None:
    """
    Change visible devices env var from CUDA to ASCEND.

    The autotune_process module uses CUDA_VISIBLE_DEVICES to determine
    which devices are visible for benchmarking. For NPU, we need to use
    ASCEND_RT_VISIBLE_DEVICES instead.
    """
    from torch._inductor import autotune_process
    autotune_process.CUDA_VISIBLE_DEVICES = "ASCEND_RT_VISIBLE_DEVICES"


def patch_tuning_process_pool() -> None:
    """
    Replace TuningProcessPool.get_device_list() for NPU multi-device autotuning.

    The original implementation uses torch.cuda.device_count() and
    CUDA_VISIBLE_DEVICES. This patch replaces it with torch.npu.device_count()
    and ASCEND_RT_VISIBLE_DEVICES.
    """
    import torch
    from torch._inductor.autotune_process import TuningProcessPool
    from torch._inductor import config

    def get_device_list(self) -> list:
        if not config.autotune_multi_device:
            return [None]

        count = torch.npu.device_count()

        if "ASCEND_RT_VISIBLE_DEVICES" in os.environ:
            devices = [int(d) for d in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
            if len(devices) > count:
                raise ValueError(
                    f"Specified visible devices exceed total devices: {devices}"
                )
            return devices

        return list(range(count))

    TuningProcessPool.get_device_list = get_device_list


def patch_triton_key() -> None:
    """
    Patch triton_key import issue for triton 3.5+.

    PyTorch 2.7.1 expects triton_key from triton.compiler.compiler, but
    triton 3.5+ doesn't have this function. We add a fallback to use
    triton.__version__ or triton_key if available.
    """
    from triton.compiler import compiler
    import triton

    # Check if triton_key exists
    if not hasattr(compiler, 'triton_key'):
        # Add triton_key as a fallback function
        def triton_key():
            """Fallback triton_key function for triton 3.5+."""
            return triton.__version__

        compiler.triton_key = triton_key

    # Also patch the codecache module to handle ImportError
    import torch._inductor.codecache as codecache
    original_get_system = codecache.CacheBase.get_system

    @functools.lru_cache(None)
    def patched_get_system() -> dict:
        try:
            from triton.compiler.compiler import triton_key
            triton_version = triton_key()
        except (ModuleNotFoundError, ImportError):
            triton_version = triton.__version__

        return original_get_system()

    codecache.CacheBase.get_system = patched_get_system


def patch_debug_output_code() -> None:
    """
    Patch DebugFormatter.output_code and DebugContext.filename to handle case when _path is None.

    When config.trace.enabled is False, self._path is None, but output_code
    is still called unconditionally. This patch makes output_code a no-op
    when _path is not set, and provides a safe fallback for filename.
    """
    from torch._inductor import debug

    original_output_code = debug.DebugFormatter.output_code
    original_filename = debug.DebugContext.filename

    def safe_output_code(self, filename: str) -> None:
        if self.handler._path is None:
            return
        original_output_code(self, filename)

    def safe_filename(self, suffix: str) -> str:
        if self._path is None:
            # Return a temp file path when _path is not set
            import tempfile
            return os.path.join(tempfile.gettempdir(), suffix)
        return original_filename(self, suffix)

    debug.DebugFormatter.output_code = safe_output_code
    debug.DebugContext.filename = safe_filename


def patch_cache_hit_debug_output() -> None:
    """
    Ensure output_code.py is generated on FX graph cache hit.

    On cache hit, PyTorch skips the entire codegen path (GraphLowering._compile_to_module()),
    which normally calls V.debug.output_code() to copy the generated .py file to the debug
    trace directory. The cache-hit path calls CompiledFxGraph.after_deserialization() instead,
    which reconstructs the artifact file on disk but never calls V.debug.output_code().

    This patch wraps after_deserialization() to also call V.debug.output_code() with the
    artifact_path, so output_code.py is available in the debug directory regardless of
    whether the cache is hit or missed.
    """
    from torch._inductor.output_code import CompiledFxGraph
    from torch._inductor.debug import V

    original_after_deserialization = CompiledFxGraph.after_deserialization

    def after_deserialization_with_debug_output(self, constants):
        artifact_path = original_after_deserialization(self, constants)
        # On cache hit, V.debug.output_code() is not called by the upstream
        # _compile_fx_inner() path. Call it here to ensure output_code.py
        # is copied to the debug trace directory.
        V.debug.output_code(artifact_path)
        return artifact_path

    CompiledFxGraph.after_deserialization = after_deserialization_with_debug_output


def get_backend_name(device: str = "npu") -> str:
    """
    Get the name of the registered backend for a device.

    Args:
        device: Device type to check (default: "npu")

    Returns:
        'new' if new inductor backend is registered
        'old' if old inductor backend is registered
        'unknown' if no backend is registered for the device

    Example:
        >>> from torch_npu._inductor_new import get_backend_name
        >>> backend = get_backend_name()
        >>> assert backend == "new"
    """
    from torch._inductor.codegen.common import device_codegens

    if device not in device_codegens:
        return "unknown"

    codegen = device_codegens[device]
    # Check if the scheduling class is our NPUScheduling
    from .codegen.scheduling import NPUScheduling
    if codegen.scheduling == NPUScheduling:
        return "new"
    return "old"

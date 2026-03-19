from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Callable, TYPE_CHECKING

from .schema import _GLOBAL_CTX

if TYPE_CHECKING:
    from .schema import Patcher, CompileSession
    from .captors import IOCaptor


class BackendAdapter(ABC):
    """Abstract base class for backend adapters."""

    name: str = ""

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def install_scheduling_hook(
        self,
        patcher: Patcher,
        session: CompileSession,
        on_define_kernel: Callable | None = None,
    ) -> None:
        ...

    @abstractmethod
    def create_io_captor(self, cpu_offload: bool = False) -> IOCaptor:
        ...


def build_arg_to_buffer(triton_kernel) -> dict[str, str]:
    """Build Triton arg name -> buffer name mapping from a TritonKernel.

    For inplace (``in_out_ptr*``) args, the mapping points to the LAST
    buffer name encountered (typically the output).

    Example return: ``{"in_ptr0": "buf3", "out_ptr0": "buf7"}``.
    """
    mapping: dict[str, str] = {}
    args = getattr(triton_kernel, "args", None)
    if args is None:
        return mapping

    for buf_name, arg_name in getattr(args, "input_buffers", {}).items():
        mapping[arg_name] = buf_name

    for buf_name, arg_name in getattr(args, "output_buffers", {}).items():
        mapping[arg_name] = buf_name

    inplace = getattr(args, "inplace_buffers", {}) or {}
    for buf_name, entry in inplace.items():
        if hasattr(entry, "inner_name"):
            arg_name = entry.inner_name
        elif isinstance(entry, (list, tuple)):
            arg_name = entry[0]
        else:
            arg_name = None
        if arg_name:
            mapping[arg_name] = buf_name

    return mapping


def build_inplace_input_mapping(
    triton_kernel,
    input_buffer_names: list[str],
) -> dict[str, str]:
    """Build ``in_out_ptr* arg_name -> input buffer name`` mapping.

    For inplace args, the kernel reads from one buffer and writes to
    another that shares the same memory slot.  This function identifies
    the INPUT buffer by cross-referencing ``InplacedBuffer.other_names``
    with the kernel's known input buffer names.

    Returns only entries for inplace args; regular ``in_ptr*`` args are
    NOT included (use ``build_arg_to_buffer`` for those).
    """
    mapping: dict[str, str] = {}
    args = getattr(triton_kernel, "args", None)
    if args is None:
        return mapping

    input_set = {n for n in input_buffer_names if isinstance(n, str)}
    seen_args: set[str] = set()

    inplace = getattr(args, "inplace_buffers", {}) or {}
    for buf_name, entry in inplace.items():
        if hasattr(entry, "inner_name"):
            arg_name = entry.inner_name
            other_names = getattr(entry, "other_names", None) or [buf_name]
        elif isinstance(entry, (list, tuple)):
            arg_name = entry[0]
            other_names = list(entry[1:]) if len(entry) > 1 else [buf_name]
        else:
            arg_name = None
            other_names = [buf_name]

        if arg_name is None or arg_name in seen_args:
            continue
        seen_args.add(arg_name)

        for oname in other_names:
            if isinstance(oname, str) and oname in input_set:
                mapping[arg_name] = oname
                break

    return mapping


class NPUTritonAdapter(BackendAdapter):
    """Backend adapter for NPU Triton (NPUTritonScheduling + NPUCachingAutotuner)."""

    name = "npu_triton"

    def is_available(self) -> bool:
        try:
            import torch_npu  # noqa: F401
            npu_backend = os.environ.get("TORCHINDUCTOR_NPU_BACKEND", "").lower()
            return npu_backend != "mlir"
        except ImportError:
            return False
    
    def install_scheduling_hook(
        self, 
        patcher, 
        session, 
        on_define_kernel: Callable | None = None
    ):
        try:
            from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling
        except ImportError:
            print("[NPUTritonAdapter] Cannot import NPUTritonScheduling, scheduling hook skipped")
            return
        
        original_define_kernel = NPUTritonScheduling.define_kernel

        def patched_define_kernel(self_sched, src_code, node_schedule, kernel, traced_graph_hash):
            result = original_define_kernel(self_sched, src_code, node_schedule, kernel, traced_graph_hash)
            if isinstance(result, (list, tuple)):
                kernel_name = result[0]
            else:
                kernel_name = result
            if on_define_kernel is not None and _GLOBAL_CTX.current_graph is not None:
                arg_to_buf = build_arg_to_buffer(kernel)
                on_define_kernel(
                    node_schedule,
                    kernel_name,
                    _GLOBAL_CTX.current_graph,
                    arg_to_buffer=arg_to_buf,
                    triton_kernel=kernel,
                )
            return result
        
        patcher.patch(NPUTritonScheduling, "define_kernel", patched_define_kernel)
    
    def create_io_captor(self, cpu_offload: bool = False) -> IOCaptor:
        from .captors import NPUTritonIOCaptor
        return NPUTritonIOCaptor(cpu_offload=cpu_offload)


class GPUTritonAdapter(BackendAdapter):
    """Backend adapter for GPU Triton (TritonScheduling + CachingAutotuner)."""

    name = "gpu_triton"

    def is_available(self) -> bool:
        import torch
        return torch.cuda.is_available()

    def install_scheduling_hook(
        self,
        patcher: Patcher,
        session: CompileSession,
        on_define_kernel: Callable | None = None,
    ) -> None:
        try:
            from torch._inductor.codegen.triton import TritonScheduling
        except ImportError:
            print("[GPUTritonAdapter] Cannot import TritonScheduling, scheduling hook skipped")
            return

        original_define_kernel = TritonScheduling.define_kernel

        def patched_define_kernel(self_sched, src_code, node_schedule, kernel):
            kernel_name = original_define_kernel(self_sched, src_code, node_schedule, kernel)
            if on_define_kernel is not None and _GLOBAL_CTX.current_graph is not None:
                arg_to_buf = build_arg_to_buffer(kernel)
                on_define_kernel(
                    node_schedule, kernel_name,
                    _GLOBAL_CTX.current_graph,
                    arg_to_buffer=arg_to_buf,
                    triton_kernel=kernel,
                )
            return kernel_name

        patcher.patch(TritonScheduling, "define_kernel", patched_define_kernel)

    def create_io_captor(self, cpu_offload: bool = False) -> IOCaptor:
        from .captors import GPUTritonIOCaptor
        return GPUTritonIOCaptor(cpu_offload=cpu_offload)


BACKEND_REGISTRY: dict[str, type[BackendAdapter]] = {}
BACKEND_REGISTRY["npu_triton"] = NPUTritonAdapter
BACKEND_REGISTRY["gpu_triton"] = GPUTritonAdapter

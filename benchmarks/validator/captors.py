from __future__ import annotations

import os
import torch
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from .schema import CaptureRecord, _GLOBAL_CTX

if TYPE_CHECKING:
    from .schema import Patcher


def _dbg_cap(*args, **kwargs):
    """Print debug message only when VALIDATOR_DEBUG is enabled."""
    if os.environ.get("VALIDATOR_DEBUG", "0") in ("1", "true", "True", "yes"):
        print("[DEBUG]", *args, **kwargs)


def _extract_kernel_name(autotuner_self) -> str:
    inductor_meta = getattr(autotuner_self, "inductor_meta", None)
    if inductor_meta and isinstance(inductor_meta, dict):
        name = inductor_meta.get("kernel_name")
        if name:
            return name
    
    fn = getattr(autotuner_self, "fn", None)
    if fn is not None:
        inner = getattr(fn, "fn", None)
        if inner is not None and hasattr(inner, "__name__"):
            return inner.__name__
        if hasattr(fn, "__name__"):
            return fn.__name__
        
    getter = getattr(autotuner_self, "get_fn_name", None)
    if callable(getter):
        try:
            return getter()
        except Exception:
            pass
    
    return "unknown"


class IOCaptor(ABC):
    """Abstract base class for runtime kernel I/O capture."""

    def __init__(self, cpu_offload: bool = False):
        self.captures: list[CaptureRecord] = []
        self.active: bool = False
        self.cpu_offload: bool = cpu_offload
        self._call_idx: int = 0
        self._original_run_fn = None

    def reset(self):
        self.captures = []
        self._call_idx = 0

    def _clone_tensor(self, t: torch.Tensor) -> torch.Tensor:
        """Clone a tensor, transferring directly to CPU when cpu_offload is enabled."""
        if self.cpu_offload:
            return t.detach().to("cpu")
        return t.detach().clone()

    @abstractmethod
    def install(self, patcher: Patcher) -> bool:
        """Install runtime hooks. Returns True on success."""
        ...

    def _record_capture(
        self,
        kernel_name: str,
        input_tensors: list[torch.Tensor],
        output_tensors: list[torch.Tensor],
        autotuner_ref=None,
        input_indices: list[int] | None = None,
        output_indices: list[int] | None = None,
        raw_args: tuple | None = None,
        raw_kwargs: dict | None = None,
        input_arg_names: list[str] | None = None,
    ):
        if self.cpu_offload:
            input_tensors = [t.to("cpu") for t in input_tensors]
            output_tensors = [t.to("cpu") for t in output_tensors]
            if raw_args is not None:
                raw_args = tuple(
                    a.detach().to("cpu") if isinstance(a, torch.Tensor) else a
                    for a in raw_args
                )

        record = CaptureRecord(
            call_idx=self._call_idx,
            kernel_name=kernel_name,
            input_tensors=input_tensors,
            output_tensors=output_tensors,
            input_shapes=[tuple(t.shape) for t in input_tensors],
            output_shapes=[tuple(t.shape) for t in output_tensors],
            autotuner_ref=autotuner_ref,
            input_indices=input_indices,
            output_indices=output_indices,
            _raw_args=raw_args,
            _raw_kwargs=raw_kwargs,
            input_arg_names=input_arg_names,
        )
        self.captures.append(record)

        invocation = _GLOBAL_CTX.current_invocation
        if invocation is not None:
            invocation.captures.append(record)

        self._call_idx += 1
    
    @staticmethod
    def _classify_args_by_signature(autotuner_self):
        """Parse triton_meta['signature'] to classify tensor args as input/output.

        Works for both GPU CachingAutotuner and NPU NPUCachingAutotuner since
        they share the same triton_meta format.

        Returns:
            ``(input_indices, output_indices, input_arg_names)`` or
            ``(None, None, None)`` if signature unavailable.

            *input_arg_names* is a list parallel to *input_indices* giving the
            Triton parameter name (e.g. ``"in_ptr0"``, ``"in_out_ptr0"``).
        """
        triton_meta = getattr(autotuner_self, "triton_meta", None)
        if not triton_meta or "signature" not in triton_meta:
            return None, None, None

        signature = triton_meta["signature"]
        input_indices: list[int] = []
        output_indices: list[int] = []
        input_arg_names: list[str] = []
        runtime_idx = 0

        fn = getattr(autotuner_self, "fn", None)
        arg_names: list[str] | None = getattr(fn, "arg_names", None) if fn else None

        for param_key, param_type in signature.items():
            if param_type == "constexpr":
                continue

            if isinstance(param_key, str):
                param_name = param_key
            elif arg_names is not None and isinstance(param_key, int) and param_key < len(arg_names):
                param_name = arg_names[param_key]
            else:
                param_name = str(param_key)

            if isinstance(param_type, str) and param_type.startswith("*"):
                if param_name.startswith("in_out_ptr"):
                    input_indices.append(runtime_idx)
                    output_indices.append(runtime_idx)
                    input_arg_names.append(param_name)
                elif param_name.startswith("in_ptr"):
                    input_indices.append(runtime_idx)
                    input_arg_names.append(param_name)
                elif param_name.startswith("out_ptr"):
                    output_indices.append(runtime_idx)
                else:
                    mutated = getattr(autotuner_self, "mutated_arg_names", [])
                    if param_name in mutated:
                        input_indices.append(runtime_idx)
                        output_indices.append(runtime_idx)
                        input_arg_names.append(param_name)
                    else:
                        input_indices.append(runtime_idx)
                        input_arg_names.append(param_name)
            runtime_idx += 1

        return input_indices, output_indices, input_arg_names
    
    def _build_hooked_run(self, original_run):
        """Build a generic hooked run() that captures I/O via signature parsing."""
        captor = self
        captor._original_run_fn = original_run

        def hooked_run(autotuner_self, *args, **kwargs):
            if not captor.active:
                return original_run(autotuner_self, *args, **kwargs)

            kernel_name = _extract_kernel_name(autotuner_self)

            input_indices, output_indices, input_arg_names = (
                captor._classify_args_by_signature(autotuner_self)
            )

            if input_indices is not None:
                input_tensors = [captor._clone_tensor(args[i]) for i in input_indices]
                raw_args = tuple(args)
                result = original_run(autotuner_self, *args, **kwargs)
                output_tensors = [captor._clone_tensor(args[i]) for i in output_indices]
                _dbg_cap(
                    f"[IOCaptor] kernel={kernel_name}: "
                    f"{len(input_tensors)} inputs (idx={input_indices}), "
                    f"{len(output_tensors)} outputs (idx={output_indices}), "
                    f"arg_names={input_arg_names}"
                )
            else:
                raw_args = None
                tensor_indices = []
                pre_clones = {}
                for i, arg in enumerate(args):
                    if isinstance(arg, torch.Tensor):
                        tensor_indices.append(i)
                        pre_clones[i] = arg.detach().clone()

                result = original_run(autotuner_self, *args, **kwargs)

                input_tensors = []
                output_tensors = []
                for i in tensor_indices:
                    if torch.equal(pre_clones[i], args[i]):
                        input_tensors.append(pre_clones[i])
                    else:
                        output_tensors.append(args[i].detach().clone())

            captor._record_capture(
                kernel_name, input_tensors, output_tensors,
                autotuner_ref=autotuner_self,
                input_indices=input_indices,
                output_indices=output_indices,
                raw_args=raw_args,
                raw_kwargs=dict(kwargs) if kwargs else None,
                input_arg_names=input_arg_names,
            )
            return result

        return hooked_run


class NPUTritonIOCaptor(IOCaptor):
    """I/O captor for NPU Triton kernels via ``NPUCachingAutotuner.run()``.

    NPU Triton inherits from ``CachingAutotuner`` but overrides ``run()``,
    so we must hook the NPU-specific subclass separately.
    """

    def install(self, patcher: Patcher) -> bool:
        try:
            from torch_npu._inductor.npu_triton_heuristics import NPUCachingAutotuner
        except ImportError:
            print("[NPUTritonIOCaptor] Cannot import NPUCachingAutotuner, hook skipped")
            return False
        
        hooked_run = self._build_hooked_run(NPUCachingAutotuner.run)
        patcher.patch(NPUCachingAutotuner, "run", hooked_run)
        return True


class GPUTritonIOCaptor(IOCaptor):
    """I/O captor for GPU Triton kernels via ``CachingAutotuner.run()``."""

    def install(self, patcher: Patcher) -> bool:
        try:
            from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        except ImportError:
            print("[GPUTritonIOCaptor] Cannot import CachingAutotuner, hook skipped")
            return False

        hooked_run = self._build_hooked_run(CachingAutotuner.run)
        patcher.patch(CachingAutotuner, "run", hooked_run)
        return True
        

class NPUMlirIOCaptor(IOCaptor):
    """I/O captor for NPU MLIR kernels via ``NpuMlirCompiler.run()``.

    Unlike Triton, MLIR packs args as ``[input_0, ..., output_0, ...]``
    with ``self.num_outputs`` outputs at the tail.  Mutated (in-place)
    buffers are tracked via ``self.mutated_indices``.
    """

    def install(self, patcher: Patcher) -> bool:
        try:
            from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.mlir_compiler import (
                NpuMlirCompiler,
            )
        except ImportError:
            print("[NPUMlirIOCaptor] Cannot import NpuMlirCompiler, hook skipped")
            return False

        hooked_run = self._build_mlir_hooked_run(NpuMlirCompiler.run)
        patcher.patch(NpuMlirCompiler, "run", hooked_run)
        return True

    def _build_mlir_hooked_run(self, original_run):
        captor = self
        captor._original_run_fn = original_run

        def hooked_run(compiler_self, *args, **kwargs):
            if not captor.active:
                return original_run(compiler_self, *args, **kwargs)

            kernel_name = getattr(compiler_self, "kernel_name", "unknown")
            num_outputs = getattr(compiler_self, "num_outputs", 0)
            mutated_indices = getattr(compiler_self, "mutated_indices", set()) or set()

            if num_outputs > 0 and len(args) >= num_outputs:
                num_inputs = len(args) - num_outputs
                input_indices = list(range(num_inputs))
                output_indices = list(range(num_inputs, len(args)))

                input_tensors = [
                    captor._clone_tensor(args[i])
                    for i in input_indices
                    if isinstance(args[i], torch.Tensor)
                ]
                input_arg_names = [f"arg_{i}" for i in input_indices if isinstance(args[i], torch.Tensor)]

                for idx in mutated_indices:
                    if idx < num_inputs and isinstance(args[idx], torch.Tensor):
                        if idx not in output_indices:
                            output_indices.append(idx)

                raw_args = tuple(args)
                result = original_run(compiler_self, *args, **kwargs)

                output_tensors = [
                    captor._clone_tensor(args[i])
                    for i in output_indices
                    if isinstance(args[i], torch.Tensor)
                ]
            else:
                raw_args = None
                tensor_indices = []
                pre_clones = {}
                for i, arg in enumerate(args):
                    if isinstance(arg, torch.Tensor):
                        tensor_indices.append(i)
                        pre_clones[i] = arg.detach().clone()

                result = original_run(compiler_self, *args, **kwargs)

                input_tensors = []
                output_tensors = []
                input_arg_names = []
                input_indices = []
                output_indices = []
                for i in tensor_indices:
                    if torch.equal(pre_clones[i], args[i]):
                        input_tensors.append(pre_clones[i])
                        input_arg_names.append(f"arg_{i}")
                        input_indices.append(i)
                    else:
                        output_tensors.append(args[i].detach().clone())
                        output_indices.append(i)

            _dbg_cap(
                f"[NPUMlirIOCaptor] kernel={kernel_name}: "
                f"{len(input_tensors)} inputs, {len(output_tensors)} outputs"
            )

            captor._record_capture(
                kernel_name,
                input_tensors,
                output_tensors,
                autotuner_ref=compiler_self,
                input_indices=input_indices,
                output_indices=output_indices,
                raw_args=raw_args,
                raw_kwargs=dict(kwargs) if kwargs else None,
                input_arg_names=input_arg_names,
            )
            return result

        return hooked_run


class NPUDvmIOCaptor(IOCaptor):
    """I/O captor for NPU DVM kernels.

    DVM has two execution paths:

    1. **Pure DVM** (``@dvm.kernel``): the decorated function's ``run()``
       is called with ``[inputs..., outputs...]``, or ``__call__`` with
       inputs only (outputs returned).
    2. **FX fallback**: falls back to ``NpuMlirCompiler.run()``.

    This captor hooks the ``dvm.kernel`` decorator to wrap both paths,
    and also hooks ``NpuMlirCompiler.run`` for the fallback path.
    """

    def install(self, patcher: Patcher) -> bool:
        installed = False

        # Hook NpuMlirCompiler.run for FX-fallback DVM kernels
        try:
            from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.mlir_compiler import (
                NpuMlirCompiler,
            )
            mlir_hook = self._build_mlir_fallback_hooked_run(NpuMlirCompiler.run)
            patcher.patch(NpuMlirCompiler, "run", mlir_hook)
            installed = True
        except ImportError:
            _dbg_cap("[NPUDvmIOCaptor] NpuMlirCompiler not available, FX-fallback hook skipped")

        # Hook dvm.kernel decorator for pure-DVM kernels
        try:
            import torch_npu._inductor.dvm as _dvm_mod
            original_kernel_deco = _dvm_mod.kernel
            captor = self

            def patched_kernel_deco(*deco_args, **deco_kwargs):
                original_decorator = original_kernel_deco(*deco_args, **deco_kwargs)

                def wrapping_decorator(builder):
                    fn = original_decorator(builder)
                    kobj = getattr(fn, "kobj", None)
                    fn_name = getattr(builder, "__name__", "unknown_dvm")

                    original_fn = fn
                    original_run = getattr(fn, "run", None)

                    def hooked_call(*args, **kwargs):
                        if not captor.active:
                            return original_fn(*args, **kwargs)
                        k_name = captor._resolve_dvm_kernel_name(kobj, fn_name)
                        input_tensors = [
                            captor._clone_tensor(a) for a in args if isinstance(a, torch.Tensor)
                        ]
                        outputs = original_fn(*args, **kwargs)
                        if isinstance(outputs, torch.Tensor):
                            output_tensors = [captor._clone_tensor(outputs)]
                        elif isinstance(outputs, (tuple, list)):
                            output_tensors = [
                                captor._clone_tensor(o) for o in outputs if isinstance(o, torch.Tensor)
                            ]
                        else:
                            output_tensors = []
                        captor._record_capture(
                            k_name, input_tensors, output_tensors,
                            autotuner_ref=kobj,
                        )
                        return outputs

                    def hooked_run(*args, **kwargs):
                        if not captor.active:
                            return original_run(*args, **kwargs)
                        k_name = captor._resolve_dvm_kernel_name(kobj, fn_name)
                        tensor_indices = []
                        pre_clones = {}
                        for i, arg in enumerate(args):
                            if isinstance(arg, torch.Tensor):
                                tensor_indices.append(i)
                                pre_clones[i] = arg.detach().clone()

                        original_run(*args, **kwargs)

                        input_tensors = []
                        output_tensors = []
                        input_indices = []
                        output_indices = []
                        for i in tensor_indices:
                            if torch.equal(pre_clones[i], args[i]):
                                input_tensors.append(pre_clones[i])
                                input_indices.append(i)
                            else:
                                output_tensors.append(args[i].detach().clone())
                                output_indices.append(i)

                        captor._record_capture(
                            k_name, input_tensors, output_tensors,
                            autotuner_ref=kobj,
                            input_indices=input_indices,
                            output_indices=output_indices,
                        )

                    hooked_call.run = hooked_run
                    hooked_call.kobj = kobj
                    return hooked_call

                return wrapping_decorator

            patcher.patch(_dvm_mod, "kernel", patched_kernel_deco)
            installed = True
        except ImportError:
            _dbg_cap("[NPUDvmIOCaptor] dvm module not available, decorator hook skipped")

        if not installed:
            print("[NPUDvmIOCaptor] No hooks could be installed")
        return installed

    def _build_mlir_fallback_hooked_run(self, original_run):
        """Reuse the MLIR-style hooked run for FX-fallback DVM kernels."""
        captor = self
        captor._original_run_fn = original_run

        def hooked_run(compiler_self, *args, **kwargs):
            if not captor.active:
                return original_run(compiler_self, *args, **kwargs)

            kernel_name = getattr(compiler_self, "kernel_name", "unknown")
            num_outputs = getattr(compiler_self, "num_outputs", 0)

            if num_outputs > 0 and len(args) >= num_outputs:
                num_inputs = len(args) - num_outputs
                input_tensors = [
                    captor._clone_tensor(args[i])
                    for i in range(num_inputs)
                    if isinstance(args[i], torch.Tensor)
                ]
                raw_args = tuple(args)
                result = original_run(compiler_self, *args, **kwargs)
                output_tensors = [
                    captor._clone_tensor(args[num_inputs + i])
                    for i in range(num_outputs)
                    if isinstance(args[num_inputs + i], torch.Tensor)
                ]
            else:
                raw_args = None
                tensor_indices = []
                pre_clones = {}
                for i, arg in enumerate(args):
                    if isinstance(arg, torch.Tensor):
                        tensor_indices.append(i)
                        pre_clones[i] = arg.detach().clone()
                result = original_run(compiler_self, *args, **kwargs)
                input_tensors = []
                output_tensors = []
                for i in tensor_indices:
                    if torch.equal(pre_clones[i], args[i]):
                        input_tensors.append(pre_clones[i])
                    else:
                        output_tensors.append(args[i].detach().clone())

            captor._record_capture(
                kernel_name, input_tensors, output_tensors,
                autotuner_ref=compiler_self,
                raw_args=raw_args,
            )
            return result

        return hooked_run

    @staticmethod
    def _resolve_dvm_kernel_name(kobj, fallback_name: str) -> str:
        if kobj is not None:
            # kernel_fullname carries the indexed name (e.g. "dvm_fused_sum_0")
            # which matches the compile-time define_kernel name.
            # kernel_name is the *short* name without numeric suffix
            # (e.g. "dvm_fused_sum") and must NOT be used for matching.
            fullname = getattr(kobj, "kernel_fullname", None)
            if fullname:
                return fullname
        # DVM builder functions are named "{kernel_fullname}_build";
        # strip the suffix so the runtime name matches compile-time.
        if fallback_name.endswith("_build"):
            return fallback_name[:-6]
        return fallback_name

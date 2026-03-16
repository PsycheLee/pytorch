from __future__ import annotations

import os
import torch
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from .schema import CaptureRecord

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

    def __init__(self):
        self.captures: list[CaptureRecord] = []
        self.active: bool = False
        self._call_idx: int = 0
        self._original_run_fn = None

    def reset(self):
        self.captures = []
        self._call_idx = 0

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
                # Clone tensors on CPU to avoid NPU graph memory pool issues
                input_tensors = []
                for i in input_indices:
                    t = args[i]
                    if t.device.type == "npu":
                        input_tensors.append(t.detach().cpu().clone())
                    else:
                        input_tensors.append(t.detach().clone())
                raw_args = tuple(args)
                result = original_run(autotuner_self, *args, **kwargs)
                output_tensors = []
                for i in output_indices:
                    t = args[i]
                    if t.device.type == "npu":
                        output_tensors.append(t.detach().cpu().clone())
                    else:
                        output_tensors.append(t.detach().clone())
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
                        # Clone on CPU to avoid NPU graph memory pool issues
                        if arg.device.type == "npu":
                            pre_clones[i] = arg.detach().cpu().clone()
                        else:
                            pre_clones[i] = arg.detach().clone()

                result = original_run(autotuner_self, *args, **kwargs)

                input_tensors = []
                output_tensors = []
                for i in tensor_indices:
                    # Need to move pre_clones back to original device for comparison
                    pre = pre_clones[i]
                    if pre.device != args[i].device:
                        pre = pre.to(args[i].device)
                    if torch.equal(pre, args[i]):
                        input_tensors.append(pre_clones[i])
                    else:
                        # Clone on CPU to avoid NPU graph memory pool issues
                        if args[i].device.type == "npu":
                            output_tensors.append(args[i].detach().cpu().clone())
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

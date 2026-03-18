import os
import sys
import importlib
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch


class MetaCompiler:
    def __init__(
        self,
        kernel_name: str = "",
        multiprocess_compile: bool = False,
        no_more_compile: bool = False,
        kernel_meta: Optional[Dict[str, Any]] = None,
        autotune: bool = True,
    ):
        kernel_meta = kernel_meta or {}

        self.kernel_name = kernel_name
        self.kernel_meta = kernel_meta

        self.dynamic = kernel_meta.get("dynamic")
        self.mutated_indices = kernel_meta.get("mutated_indices") or []
        self.kernel_hash = kernel_meta.get("kernel_hash")
        self.signature = kernel_meta.get("signature")
        self.ranks = kernel_meta.get("ranks")
        self.num_outputs = kernel_meta.get("num_outputs")
        self.num_call_functions = kernel_meta.get("num_call_functions")
        self.device_index = kernel_meta.get("device_index", 0)
        self.traced_graph_hash = kernel_meta.get("traced_graph_hash", 0)

        self.multiprocess_compile = multiprocess_compile
        self.no_more_compile = no_more_compile
        self.autotune = autotune

        self._fallback_call: Optional[Callable[..., Any]] = None
        self._nc_input_indices: Optional[List[int]] = None
        self._nc_output_indices: Optional[List[int]] = None

        self.compile_success: bool = False


    def compile(self, *args, **kwargs):
        raise NotImplementedError

    def _run_compiled(self, *args, **kwargs):
        raise NotImplementedError


    def _normalize_contiguous_args(
        self, args: List[Any]
    ) -> Tuple[List[Any], Optional[List[torch.Tensor]]]:
        meta = self.kernel_meta or {}
        num_outputs = int(meta.get("num_outputs") or 0)
        num_call_functions = int(meta.get("num_call_functions") or 0)

        if num_outputs < 0 or len(args) < num_outputs:
            return args, None

        num_inputs = len(args) - num_outputs

        if self._nc_input_indices is None:
            self._nc_input_indices = []
            if num_call_functions > 0:
                input_slice = args[:num_inputs] if num_outputs > 0 else args
                for idx, arg in enumerate(input_slice):
                    if not isinstance(arg, torch.Tensor) or arg.is_contiguous():
                        continue
                    args[idx] = arg.contiguous()
                    self._nc_input_indices.append(idx)
        else:
            for idx in self._nc_input_indices:
                if idx < len(args) and isinstance(args[idx], torch.Tensor):
                    args[idx] = args[idx].contiguous()

        if num_outputs == 0:
            return args, None

        original_outputs: Optional[List[torch.Tensor]] = None
        if self._nc_output_indices is None:
            self._nc_output_indices = []
            original_outputs = []
            for j, out in enumerate(args[num_inputs:]):
                if not isinstance(out, torch.Tensor) or out.is_contiguous():
                    continue
                tmp = torch.empty(out.shape, dtype=out.dtype, device=out.device)
                out_idx = num_inputs + j
                original_outputs.append(out)
                args[out_idx] = tmp
                self._nc_output_indices.append(out_idx)
        else:
            original_outputs = []
            for out_idx in self._nc_output_indices:
                tmp = torch.empty(
                    args[out_idx].shape, dtype=args[out_idx].dtype, device=args[out_idx].device
                )
                original_outputs.append(args[out_idx])
                args[out_idx] = tmp

        return args, original_outputs

    def _copy_back_non_contiguous_outputs(
        self,
        args_list: List[Any],
        original_outputs: Optional[List[torch.Tensor]],
    ) -> None:
        if original_outputs and self._nc_output_indices:
            for orig, idx in zip(original_outputs, self._nc_output_indices):
                orig.copy_(args_list[idx])


    def _fx_graph_call_factory(self, module: torch.nn.Module, num_outputs: int) -> Callable[..., Any]:
        def module_call(*args, **kwargs):
            actual_args = args[:-num_outputs] if num_outputs > 0 else args
            actual_outputs = module.forward(*actual_args)
            if num_outputs > 0:
                for out1, out2 in zip(actual_outputs, args[-num_outputs:]):
                    if isinstance(out1, torch.Tensor) and not out1.is_contiguous():
                        out1 = out1.contiguous()
                    out2.data = out1.data
            return None
        return module_call

    def _load_traced_graph_model(self) -> torch.nn.Module:
        meta = self.kernel_meta or {}
        traced_graph_hash = meta.get("traced_graph_hash")
        if not traced_graph_hash:
            raise RuntimeError("traced_graph_hash missing, cannot build FX fallback")

        traced_graph_cache = meta.get("traced_graph_cache")
        if traced_graph_cache is None:
            raise RuntimeError("traced_graph_cache missing, cannot locate traced graph dump")

        base_cache = os.getenv("TORCHINDUCTOR_CACHE_DIR", "")
        dump_root = os.path.join(base_cache, traced_graph_cache)
        dump_path = os.path.join(dump_root, str(self.device_index), traced_graph_hash)

        sys.path.append(dump_path)
        try:
            module = importlib.import_module(traced_graph_hash)
        finally:
            sys.path.remove(dump_path)

        Model = getattr(module, traced_graph_hash, None)
        if Model is None:
            raise RuntimeError("Cannot find valid graph module class in traced graph dump")

        return Model()

    def build_fx_fallback(self) -> Callable[..., Any]:
        num_outputs = int((self.kernel_meta or {}).get("num_outputs") or 0)
        model = self._load_traced_graph_model()
        return self._fx_graph_call_factory(model, num_outputs)

    def run(self, *args, **kwargs):
        args_list = list(args)
        args_list, original_outputs = self._normalize_contiguous_args(args_list)

        if self.compile_success:
            ret = self._run_compiled(*tuple(args_list), **kwargs)
        else:
            if self._fallback_call is None:
                self._fallback_call = self.build_fx_fallback()
            ret = self._fallback_call(*tuple(args_list), **kwargs)

        self._copy_back_non_contiguous_outputs(args_list, original_outputs)
        return ret
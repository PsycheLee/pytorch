from itertools import count
from typing import Any, Dict, List, Optional, Tuple
import os
import sys
import importlib
from pathlib import Path
import re
import tempfile
import getpass
import sympy
import torch
import torch_npu
from torch._inductor import config, metrics
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.codegen.simd import code_hash
from torch._inductor.codegen.triton import (
    FixedTritonConfig,
    TritonKernel,
    TritonScheduling,
)
from torch._inductor.codecache import get_path
from torch._inductor.scheduler import Scheduler
from torch._inductor.utils import (
    get_fused_kernel_name,
    get_kernel_metadata,
)
from torch._inductor.virtualized import V
from torch_mlir.compiler_utils import OutputType

from ... import config as anir_config
from ...npu.utils import (
    is_fx_dynamic,
    logger,
    modify_gm_for_acc_comp,
    npu_cast_to_prim_cast,
    scalarize_tensor_ops_on_scalars,
    get_num_call_functions,
    to_folder,
)
from ...npu.codegen.metakernel import NpuMetaKernel, NpuMetaScheduling, create_fx_from_snodes_by_traced_graph

try:
    from akg.kernel import Kernel as MlirKernel
except ImportError:
    logger.warning("akg is not installed, install it first.")

id_iter = count()

FORCE_FALLBACK_KERNELS = {}


def default_cache_dir() -> str:
    sanitized_username = re.sub(r'[\/:*?"<>|]', "", getpass.getuser())
    return os.path.join(tempfile.gettempdir(), "torchinductor" + sanitized_username)


def ensure_cache_dir() -> str:
    cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if cache_dir is None:
        cache_dir = default_cache_dir()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return cache_dir


class AkgCompiler:
    def __init__(self, kernel_meta=None):
        self.kernel_name = kernel_meta.get('kernel_name')
        self.kernel_meta = kernel_meta
        self.kernel = MlirKernel(kernel_meta)
        self.compile_success = False
        self.fallback_call = None
        self._nc_input_indices = None  # type: Optional[List[int]]
        self._nc_output_indices = None  # type: Optional[List[int]]

    def force_fallback(self, kernel_name: str) -> bool:
        k = self.kernel_name
        if not k:
            return False
        ff = FORCE_FALLBACK_KERNELS
        return k in ff

    def compile(self, input_mlir):
        if self.force_fallback(self.kernel_name):
            self.compile_success = False
            self.fallback_call = self._build_fx_fallback()
            logger.warning(
                f"AKG compile skipped for {self.kernel_name}, "
                f"forced fallback to FX by whitelist/blacklist."
            )
            return

        try:
            import torch_mlir
            from torch_mlir import ir
            from torch_mlir.compiler_utils import run_pipeline_with_repro_report

            ctx = ir.Context()
            torch_mlir.dialects.torch.register_dialect(ctx)
            mlir_module = ir.Module.parse(input_mlir, context=ctx)
            run_pipeline_with_repro_report(
                mlir_module,
                "builtin.module(torch-backend-to-linalg-on-tensors-backend-pipeline)",
                "Lowering Torch Backend IR -> Linalg-on-Tensors Backend IR",
            )
            self.kernel.compile(str(mlir_module))
            self.compile_success = True
        except Exception as e:
            self.compile_success = False
            self.fallback_call = self._build_fx_fallback()

            logger.warning(
                f"AKG compile failed for {self.kernel_name}, "
                f"fallback to FX. reason: {e}"
            )

    def _normalize_contiguous_args_like_mlir(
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

        original_outputs: Optional[List[torch.Tensor]] = None
        if num_outputs == 0:
            return args, None

        if self._nc_output_indices is None:
            self._nc_output_indices = []
            original_outputs = []
            for j, arg in enumerate(args[num_inputs:]):
                if not isinstance(arg, torch.Tensor) or arg.is_contiguous():
                    continue
                contiguous_output = torch.empty(
                    arg.shape, dtype=arg.dtype, device=arg.device
                )
                arg_idx = num_inputs + j
                original_outputs.append(arg)
                args[arg_idx] = contiguous_output
                self._nc_output_indices.append(arg_idx)
        else:
            original_outputs = []
            for idx in self._nc_output_indices:
                contiguous_output = torch.empty(
                    args[idx].shape, dtype=args[idx].dtype, device=args[idx].device
                )
                original_outputs.append(args[idx])
                args[idx] = contiguous_output

        return args, original_outputs

    def run(self, *args, **kwargs):
        args_list = list(args)
        args_list, original_outputs = self._normalize_contiguous_args_like_mlir(args_list)
        run_tuple = tuple(args_list)
        if self.compile_success:
            ret = self.kernel.run(*run_tuple, **kwargs)
        else:
            if self.fallback_call is None:
                raise RuntimeError("No valid fallback callable.")
            ret = self.fallback_call(*run_tuple, **kwargs)
        if original_outputs and self._nc_output_indices:
            for orig, idx in zip(original_outputs, self._nc_output_indices):
                orig.copy_(args_list[idx])
        return ret

    def _build_fx_fallback(self):
        cache_dir = ensure_cache_dir()
        num_outputs = self.kernel_meta.get('num_outputs', 0)

        def fx_graph_call(module: torch.nn.Module, num_outputs):
            def module_call(*args, **kwargs):
                actual_args = args[:-num_outputs]
                actual_outputs = module.forward(*actual_args)
                for out1, out2 in zip(actual_outputs, args[-num_outputs:]):
                    out2.data = out1.data
            return module_call

        traced_graph_hash = self.kernel_meta.get('traced_graph_hash')
        traced_graph_cache = os.path.join(
            cache_dir,
            self.kernel_meta.get('traced_graph_cache') or "traced_graph_cache"
        )

        device_index = self.kernel_meta.get('device_index')
        dump_path = os.path.join(
            traced_graph_cache, str(device_index), traced_graph_hash
        )

        sys.path.append(dump_path)
        module = importlib.import_module(traced_graph_hash)
        sys.path.remove(dump_path)

        Model = getattr(module, traced_graph_hash)
        if Model is None:
            raise RuntimeError('Cannot find valid graph module!')

        model = Model()
        return fx_graph_call(model, num_outputs)


class AkgKernel(NpuMetaKernel):

    def get_mlir_output_type(self):
        return OutputType.RAW

    def call_kernel(self, name: str, node=None):
        wrapper = V.graph.wrapper_code
        call_args = self.get_call_args()
        
        if len(call_args) > 0:
            wrapper.generate_kernel_call(
                name,
                call_args,
            )


class AkgScheduling(NpuMetaScheduling):
    meta_kernel_type = AkgKernel

    def __init__(self, sched: Scheduler):
        super().__init__(sched)
    
    def _get_kernel_prefix(self) -> str:
        return "akg"

    def _get_compile_api(self) -> str:
        return "akg_auto_fallback"

    def _prepare_kernel_meta(self, mlir_kernel, device, name, hash_val, num_calls) -> dict:
        meta = super()._prepare_kernel_meta(mlir_kernel, device, name, hash_val, num_calls)
        meta['kernel_name'] = name
        meta['dynamic'] = mlir_kernel._is_dynamic
        return meta

    def _handle_auto_fallback_mode(self, compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment, mlir_kernel=None):
        src_code = src_code.replace("MODEL_NAME", name)
        
        _basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")
        
        compile_wrapper.writeline(f"async_compile.{self._get_compile_api()}({subs_name!r}, '''")
        compile_wrapper.splice(src_code, strip=True)
        compile_wrapper.writeline(f"''', kernel_meta={meta})")

        metadata_comment = f"# kernel path: {kernel_path}"

        origins, detailed_origins = get_kernel_metadata(mlir_kernel._snodes, wrapper)
        metadata_comment += "\n" + origins + "\n" + detailed_origins
        
        wrapper.define_kernel(name, compile_wrapper.getvalue(), metadata_comment)

        if metrics.is_metric_table_enabled("kernel_metadata"):
            metrics.log_kernel_metadata(name, kernel_path, src_code)

    def _handle_default_mode(self, compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment):
        
        self._handle_auto_fallback_mode(compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment)
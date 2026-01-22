from itertools import count
from typing import Dict, List, Optional
import os
import re
import tempfile
import getpass
import sympy
import torch
import torch_mlir
import sys
import importlib
from pathlib import Path
from torch._functorch.aot_autograd import (
    get_aot_compilation_context,
    set_model_name,
    )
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
from torch._functorch.aot_autograd import (
    set_model_name,
    get_aot_compilation_context,
)
from torch_mlir.compiler_utils import OutputType
from ... import config as anir_config
from ...npu.utils import (
    is_fx_dynamic,
    logger,
    modify_gm_for_acc_comp,
    npu_cast_to_prim_cast,
    scalarize_tensor_ops_on_scalars,
    get_num_call_functions,
    to_folder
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
            self.kernel.compile(input_mlir)
            self.compile_success = True
        except Exception as e:
            self.compile_success = False
            self.fallback_call = self._build_fx_fallback()

            logger.warning(
                f"AKG compile failed for {self.kernel_name}, "
                f"fallback to FX. reason: {e}"
            )
        
    def run(self, *args, **kwargs):
        if self.compile_success:
            return self.kernel.run(*args, **kwargs)
        else:
            if self.fallback_call is None:
                raise RuntimeError("No valid fallback callable.")
            return self.fallback_call(*args, **kwargs)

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
        return OutputType.LINALG_ON_TENSORS

    def run_mlir_pipeline(self, mlir_module):
        pass

    def call_kernel(self, name: str, node=None):
        wrapper = V.graph.wrapper_code
        call_args = self.get_call_args()
        
        if len(call_args) > 0:
            wrapper.generate_kernel_call(
                name,
                call_args,
            )

class AkgScheduling(NpuMetaScheduling):
    kernel_type = AkgKernel

    def __init__(self, sched: Scheduler):
        super().__init__(sched)

    def select_tiling(self, node_schedule, numel, reduction_numel):
        return None

    def create_kernel_choices(self, kernel_features, tilings, kwargs):
        return []
    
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
        
        from torch._inductor.codecache import get_path
        _basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")
        
        compile_wrapper.writeline(f"async_compile.{self._get_compile_api()}({subs_name!r}, '''")
        compile_wrapper.splice(src_code, strip=True)
        compile_wrapper.writeline(f"''', kernel_meta={meta})")

        metadata_comment = f"# kernel path: {kernel_path}"

        from torch._inductor.utils import get_kernel_metadata
        origins, detailed_origins = get_kernel_metadata(mlir_kernel._snodes, wrapper)
        metadata_comment += "\n" + origins + "\n" + detailed_origins
        
        wrapper.define_kernel(name, compile_wrapper.getvalue(), metadata_comment)

        from torch._inductor import metrics
        if metrics.is_metric_table_enabled("kernel_metadata"):
            metrics.log_kernel_metadata(name, kernel_path, src_code)

    def _handle_default_mode(self, compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment):
        
        self._handle_auto_fallback_mode(compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment)

    def codegen_node_schedule(self, kernel_features, nodes):
        node_schedule = kernel_features.node_schedule

        traced_graph, call_args, compile_kwargs = create_fx_from_snodes_by_traced_graph(nodes, None)
        
        akg_kernel = AkgKernel(traced_graph, nodes, call_args, **compile_kwargs)
        
        with V.set_kernel_handler(akg_kernel):
            src_code = akg_kernel.codegen_kernel()

        kernel_name = self.define_kernel(src_code, akg_kernel, traced_graph)

        for node in kernel_features.scheduler_nodes():
            node.mark_run()
        
        self.codegen_comment(node_schedule)

        akg_kernel.call_kernel(kernel_name, None)
        
        self.scheduler.free_buffers()
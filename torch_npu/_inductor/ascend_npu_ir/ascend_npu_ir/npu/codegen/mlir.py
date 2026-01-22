import os
import copy
import sympy
import collections
import textwrap

import torch
import torch_mlir
from sympy import Expr, Integer
from itertools import count
from torch._dynamo.utils import counters

from typing import List, Union, Optional, Tuple, Any, Dict

from torch.fx.experimental.proxy_tensor import make_fx
from torch._inductor.scheduler import BaseSchedulerNode, Scheduler, WhyNoFuse
from torch.utils._ordered_set import OrderedSet
from torch._inductor.codegen.simd import (
    log,
    OrderedSet,
    EnableReduction,
    DisableReduction,
    SIMDKernel,
    SIMDKernelFeatures,
    MultiKernel,
    code_hash
)
from torch._inductor.codegen.triton import (
    SIMDScheduling,
    FixedTritonConfig,
)

from torch._inductor.ir import IRNode

from torch._inductor.codegen.common import (
    IndentedBuffer,
    Kernel,
)

from torch._inductor.codegen.triton import (
    TritonKernel
)

from torch._inductor.utils import (
    get_fused_kernel_name,
)
from torch._inductor import config, ir, scheduler
from ... import config as anir_config
from torch._inductor.virtualized import V
from ...npu.utils import (
    MLIRProcessor,
    parse_fx_example_inputs,
    fx_graph_op_types,
    npu_cast_to_prim_cast,
    get_fx_graph_code,
    scalarize_tensor_ops_on_scalars,
    to_folder,
    modify_gm_for_acc_comp,
    get_num_call_functions,
    is_fx_dynamic,
    view_to_reshape
)
from ...npu.codegen.metakernel import NpuMetaKernel, NpuMetaScheduling, create_fx_from_snodes_by_traced_graph

if anir_config.enable_graph_trace:
    from ...npu.inductor_patch.lowering import (
        merge_fx_graphs,
        map_strings_to_operators
    )

id_iter = count()

class NpuMlirKernel(NpuMetaKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def get_mlir_output_type(self):        
        from torch_mlir.compiler_utils import OutputType
        return OutputType.RAW

    def run_mlir_pipeline(self, mlir_module):
        from torch_mlir.compiler_utils import run_pipeline_with_repro_report
        
        run_pipeline_with_repro_report(
            mlir_module,
            f"builtin.module(torch-lower-to-backend-contract)",
            "Lowering TorchFX IR -> Torch Backend IR",
        )

        with mlir_module.context:
            for func in mlir_module.body.operations:
                if isinstance(func, torch_mlir.dialects.func.FuncOp):
                    func.attributes["torch.assume_strict_symbolic_shapes"] = torch_mlir.ir.UnitAttr.get()        

class NpuMlirScheduling(NpuMetaScheduling):

    kernel_type = NpuTritonKernel

    def __init__(self, scheduler: Scheduler):
        super().__init__(scheduler)
        self._current_mlir_kernel = None

    def select_tiling(self, node_schedule, numel, reduction_numel):
        return super(NpuBaseScheduling, self).select_tiling(node_schedule, numel, reduction_numel)

    def create_kernel_choices(self, kernel_features, tilings, kwargs):
        placeholder_kernel = self.kernel_type(
            gm=None, 
            snodes=[], 
            call_args=[], 
            num_outputs=0, 
            non_contiguous_indices=[],
            mutated_indices=[]
        )
        
        if tilings and tilings[0] is not None:
            placeholder_kernel.tiling = tilings[0]
            
        return [placeholder_kernel]

    def codegen_node_schedule_with_kernel(self, node_schedule, kernel):
        if not anir_config.traced_graph_cache:
            anir_config.traced_graph_cache = "traced_graph_cache"
        cache_dir = os.getenv("TORCHINDUCTOR_CACHE_DIR")
        cache_path = os.path.join(cache_dir, anir_config.traced_graph_cache)
        os.makedirs(cache_path, exist_ok=True)

        traced_graph, call_args, compile_kwargs = create_fx_from_snodes_by_traced_graph(
            self._nodes_to_compile, kernel
        )

        mlir_kernel = self.kernel_type(traced_graph, self._nodes_to_compile, call_args, **compile_kwargs)
        
        self._last_mlir_kernel = mlir_kernel

        with V.set_kernel_handler(mlir_kernel):
            src_code = mlir_kernel.codegen_kernel()

        kernel_name = self.define_kernel(src_code, mlir_kernel, traced_graph)
        
        kernel.kernel_name = kernel_name
        kernel.code_hash = code_hash(src_code)
        kernel._call_args = mlir_kernel._call_args 
        kernel._gm = mlir_kernel._gm
        kernel.num_outputs = mlir_kernel.num_outputs
        kernel.mutated_indices = mlir_kernel.mutated_indices

    def _get_kernel_prefix(self) -> str:
        return "mlir"

    def _get_compile_api(self) -> str:
        return "mlir_auto_fallback"

    def _prepare_kernel_meta(self, mlir_kernel, device, name, hash_val, num_calls) -> dict:
        meta = super()._prepare_kernel_meta(mlir_kernel, device, name, hash_val, num_calls)
        device_name = None
        kernel_name = None

        return meta

    def _handle_default_mode(self, compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment):
        src_code = src_code.replace("MODEL_NAME", name)
        
        mlir_processor = MLIRProcessor()
        processed_src_code, kernel_info = mlir_processor.get_named_op_str(src_code, name, dynamic=meta.get('dynamic'))
        
        ABI_KEYS = {"output_arg_indices", "mutated_indices", "non_contiguous_indices", "alias_map"}

        for k, v in kernel_info.items():
            if k not in meta and k not in ABI_KEYS:
                meta[k] = v

        for k in ABI_KEYS:
            if k in kernel_info and k not in meta:
                meta[k] = kernel_info[k]

        compile_wrapper.writeline(f"async_compile.mlir({name!r}, '''")
        compile_wrapper.splice(processed_src_code, strip=True)
        compile_wrapper.writeline(
            f"''', device_str='{V.graph.scheduler.current_device.type}')"
        )

        if anir_config.debug:
            comment = 'related Nodes: ' + '+'.join(fx_graph_op_types(self._last_mlir_kernel._gm))
            metadata_comment = f"'''\nsource fx graph:\n{comment}\n{self._last_mlir_kernel._gm.print_readable(print_output=False)}\n'''"
            
        wrapper.define_kernel(name, compile_wrapper.getvalue(), metadata_comment)

    def _handle_auto_fallback_mode(self, compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment, mlir_kernel=None):
        src_code = src_code.replace("MODEL_NAME", name)
        
        mlir_processor = MLIRProcessor()
        processed_src_code, kernel_info = mlir_processor.get_named_op_str(src_code, name, dynamic=meta.get('dynamic'))
        
        ABI_KEYS = {"output_arg_indices", "mutated_indices", "non_contiguous_indices", "alias_map"}

        for k, v in kernel_info.items():
            if k not in meta and k not in ABI_KEYS:
                meta[k] = v

        for k in ABI_KEYS:
            if k in kernel_info and k not in meta:
                meta[k] = kernel_info[k]

        if 'PY_DIR_PATH' in os.environ:
            kernel_path = os.path.join(os.environ['PY_DIR_PATH'], name + '.mlir')
            with open(kernel_path, 'w') as f:
                f.write(processed_src_code)

        compile_wrapper.writeline(f"{name} = async_compile.mlir_auto_fallback({name!r}, '''")
        compile_wrapper.splice(processed_src_code, strip=True)
        compile_wrapper.writeline(f"''', kernel_meta={meta})")

        wrapper.define_kernel(name, compile_wrapper.getvalue(), metadata_comment)

    def _dump_fx_graph_for_fallback(self, mlir_kernel, device, graph_hash, kernel_name, compile_code):
        cache_root = os.getenv("TORCHINDUCTOR_CACHE_DIR")
        dump_path = os.path.join(
            cache_root, 
            anir_config.traced_graph_cache, 
            str(device.index), 
            graph_hash
        )
        
        if not os.path.exists(dump_path):
            os.makedirs(dump_path, exist_ok=True)
            to_folder(mlir_kernel._gm, dump_path, graph_hash=graph_hash, module_name=graph_hash)

        if anir_config.fx_subgraph_dump_path is not None:
            subgraph_dump_path = os.path.join(anir_config.fx_subgraph_dump_path, str(device.index), kernel_name)
            os.makedirs(subgraph_dump_path, exist_ok=True)
            
            num_args = len(mlir_kernel._gm.code.split('forward(', )[1].split(')')[0].split(', ')) - 1
            
            fx_graph_code = get_fx_graph_code(mlir_kernel._gm.code, num_args, runnable=False, kernel_code=compile_code, kernel_name=kernel_name)
            runnable_fx_graph_code = get_fx_graph_code(mlir_kernel._gm.code, num_args, runnable=True, kernel_code=compile_code, kernel_name=kernel_name)
            
            with open(os.path.join(subgraph_dump_path, f'{kernel_name}.py'), 'w') as f:
                f.write(fx_graph_code)
            with open(os.path.join(subgraph_dump_path, f'runnable_{kernel_name}.py'), 'w') as f:
                f.write(runnable_fx_graph_code)

            if "mlir_auto_fallback" in compile_code:
                pass


    def codegen_node_schedule(self, kernel_features, nodes):
        return super().codegen_node_schedule(kernel_features, nodes)
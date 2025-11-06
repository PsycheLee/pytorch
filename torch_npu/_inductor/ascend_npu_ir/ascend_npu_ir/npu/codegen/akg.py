import os
import copy
import sympy
import textwrap
import subprocess
import ctypes
import re
import numpy as np
try: 
    from akg.kernel import Kernel as AKGKernel
except:
    raise ImportError("akg is not installed, install it first.")

import torch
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
    TritonScheduling,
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
    get_kernel_metadata,
)

from torch._inductor import config, ir, scheduler, metrics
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

from ...npu.codegen.mlir import NpuMlirKernel, create_fx_from_snodes_by_traced_graph
from torch._inductor.codecache import get_path

if anir_config.enable_graph_trace:
    from ...npu.inductor_patch.lowering import (
        merge_fx_graphs,
        map_strings_to_operators
    )

id_iter = count()

class AkgCompiler:
    def __init__(self, kernel_meta=None):
        self.kernel_name = kernel_meta.get('kernel_name')
        self.dynamic = kernel_meta.get('dynamic')
        self.num_outputs = kernel_meta.get('num_outputs')
        self.device_id = kernel_meta.get('device_index')
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_so_dir = os.path.join(self.base_dir, "data/")
        output_indexes = self._get_output_index()
        self.kernel = AKGKernel(self.output_so_dir, self.kernel_name, "ascend", self.dynamic, self.device_id, output_indexes)

    def _get_output_index(self):
        result = [-i for i in range(1, self.num_outputs + 1)]
        return result

    def compile_mlir(self, input_mlir):
        mlir_file_name = f"{self.kernel_name}_out.mlir"
        mlir_file_path = os.path.join(self.base_dir, mlir_file_name)
        os.makedirs(self.output_so_dir, exist_ok=True)
        output_so_path = os.path.join(self.output_so_dir, f"{self.kernel_name}.so")
        self.kernel.compile_mlir_from_str(input_mlir, mlir_file_path, output_so_path)

    def run(self, *args, **kwargs):
        so_file_path = os.path.join(self.output_so_dir, f"lib{self.kernel_name}.so")
        if not os.path.exists(so_file_path):
            raise FileNotFoundError(f"can not find .so file in path: {so_file_path}")
        
        try:
            self.kernel.run(*args,**kwargs)
        except Exception as e:
            raise Exception(f"exec lib{self.kernel_name}.so error, error msg: {str(e)}") from e

class AkgKernel(TritonKernel):
    def __init__(self,
            tiling: Dict[str, sympy.Expr],
            min_elem_per_thread=0,
            optimize_mask=True,
            fixed_config: Optional[FixedTritonConfig] = None,
            **kwargs):
        super().__init__(
            tiling,
            min_elem_per_thread=min_elem_per_thread,
            optimize_mask=optimize_mask,
            fixed_config = fixed_config,
            **kwargs,
        )

    @staticmethod
    def inductor_meta_common():
        return {}

    """
    def call_kernel(self, call_args, name: str):
        wrapper = V.graph.wrapper_code
        for call_arg in call_args:
            if call_arg.startswith('_'):
                expression = map_strings_to_operators(call_arg)
                wrapper.writeline(f'{call_arg} = {expression}')
        if len(call_args) > 0:
            wrapper.generate_kernel_call(
                name,
                call_args,
            )
    """
    def codegen_kernel(self, Name=None):
        nodes = self.features.node_schedule
        traced_graph, call_args, compile_kwargs = create_fx_from_snodes_by_traced_graph(nodes, None)
        mlir_kernel = NpuMlirKernel(traced_graph, nodes, call_args, **compile_kwargs)
        with V.set_kernel_handler(mlir_kernel):
            src_code = mlir_kernel.codegen_kernel()
        return src_code

class AkgScheduling(TritonScheduling):
    kernel_type = AkgKernel

    def __init__(self, scheduler:Scheduler):
        super().__init__(scheduler)

    def define_kernel(self, src_code, node_schedule, mode=None):
        wrapper = V.graph.wrapper_code
        if src_code in wrapper.src_to_kernel:
            kernel_name = wrapper.src_to_kernel[src_code]
        else:
            fused_name = (
                get_fused_kernel_name(node_schedule, config.triton.descriptive_names)
                if config.triton.descriptive_names
                else ""
            )
            kernel_name = "_".join(
                ["mlir", fused_name, wrapper.next_kernel_suffix(), "auto_fallback"]
            )
            traced_graph, call_args, compile_kwargs = create_fx_from_snodes_by_traced_graph(node_schedule, None)
            is_dynamic = is_fx_dynamic(traced_graph)
            mlir_processor = MLIRProcessor()
            src_code, kernel_info = mlir_processor.get_named_op_str(src_code, kernel_name, is_dynamic)
            current_device = V.graph.get_current_device_or_throw()
            
            kernel_meta = {
                'device_str': current_device.type,
                'device_index': current_device.index,
                'kernel_name': kernel_name,
                'num_outputs': compile_kwargs.get('num_outputs'),
                # 'non_contiguous_indices': mlir_kernel.non_contiguous_indices,
                'dynamic': is_dynamic,
                # 'mutated_indices': mlir_kernel.mutated_indices,
                # 'traced_graph_cache': anir_config.traced_graph_cache,
                # 'traced_graph_hash': traced_graph_hash,
                # 'num_call_functions': num_call_functions,
                # **kernel_info
            }
            wrapper.src_to_kernel[src_code] = kernel_name
            subs_name = kernel_name if config.triton.unique_kernel_names else "mlir_"

            src_code = src_code.replace("MODEL_NAME", kernel_name)
            _basename, _, kernel_path = get_path(code_hash(src_code.strip()),"py")
            compile_wrapper = IndentedBuffer()
            compile_wrapper.writeline(f"async_compile.akg_auto_fallback({subs_name!r}, '''")
            compile_wrapper.splice(src_code, strip=True)
            compile_wrapper.writeline(f"''', kernel_meta={kernel_meta})")

            metadata_comment = f"# kernel path: {kernel_path}"
            origins, detailed_origins = get_kernel_metadata(node_schedule, wrapper)
            metadata_comment += "\n" + origins + "\n" + detailed_origins
            wrapper.define_kernel(
                kernel_name, compile_wrapper.getvalue(), metadata_comment
            )

            if metrics.is_metric_table_enabled("kernel_metadata"):
                metrics.log_kernel_metadata(kernel_name, kernel_path, src_code)
        
        return kernel_name
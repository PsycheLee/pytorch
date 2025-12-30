from itertools import count
from typing import Dict, List, Optional

import sympy
import torch_mlir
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
from torch_mlir.fx import stateless_fx_import

from ... import config as anir_config
from ...npu.utils import (
    is_fx_dynamic,
    logger,
    modify_gm_for_acc_comp,
    npu_cast_to_prim_cast,
    scalarize_tensor_ops_on_scalars,
)
from ...npu.codegen.mlir import create_fx_from_snodes_by_traced_graph, NpuMlirScheduling, NpuMlirKernel

try:
    from akg.kernel import Kernel as MlirKernel
except ImportError:
    logger.warning("akg is not installed, install it first.")

id_iter = count()


class AkgCompiler:
    def __init__(self, kernel_meta=None):
        self.kernel_name = kernel_meta.get('kernel_name')
        self.kernel = MlirKernel(kernel_meta)

    def compile(self, input_mlir):
        self.kernel.compile(input_mlir)
        
    def run(self, *args, **kwargs):
        self.kernel.run(*args, **kwargs)


class AkgKernel(NpuMlirKernel):
    def codegen_kernel(self, name=None):
        code = IndentedBuffer()

        import torch_mlir
        from ..torch_mlir_patch import stateless_fx_import
        from torch._functorch.aot_autograd import (
            set_model_name,
            get_aot_compilation_context,
        )
        from torch_mlir.compiler_utils import (
            run_pipeline_with_repro_report,
            lower_mlir_module,
        )
        from torch_mlir.compiler_utils import OutputType

        scalarize_tensor_ops_on_scalars(self._gm_with_prim_cast)
        set_model_name(f'MODEL_NAME')
        *_, model_name, nth_graph = get_aot_compilation_context()

        mlir_module = stateless_fx_import(
            self._gm_with_prim_cast, 
            model_name=model_name,
            output_type=OutputType.LINALG_ON_TENSORS,
            import_symbolic_shape_expressions=False)

        code.splice(f'{str(mlir_module)}')

        return code.getvalue()


class AkgScheduling(NpuMlirScheduling):
    kernel_type = AkgKernel

    def __init__(self, sched: Scheduler):
        super().__init__(sched)
    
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

    def define_kernel(self, src_code, mlir_kernel, traced_graph, mode=None):
        wrapper = V.graph.wrapper_code
        kernel_key = (src_code, tuple(mlir_kernel.non_contiguous_indices))
        
        if kernel_key in wrapper.src_to_kernel:
            kernel_name = wrapper.src_to_kernel[kernel_key]
        else:
            fused_name = (
                get_fused_kernel_name(mlir_kernel._snodes, config.triton.descriptive_names)
                if config.triton.descriptive_names
                else ""
            )
            kernel_name = "_".join(
                ["akg", fused_name, wrapper.next_kernel_suffix(), "auto_fallback"]
            )
            is_dynamic = mlir_kernel._is_dynamic
            current_device = V.graph.get_current_device_or_throw()
            
            kernel_meta = {
                'device_str': current_device.type,
                'device_index': current_device.index,
                'kernel_name': kernel_name,
                'num_outputs': mlir_kernel.num_outputs,
                'non_contiguous_indices': mlir_kernel.non_contiguous_indices,
                'dynamic': is_dynamic,
                'mutated_indices': mlir_kernel.mutated_indices,
            }
            wrapper.src_to_kernel[kernel_key] = kernel_name
            subs_name = kernel_name if config.triton.unique_kernel_names else "akg_"

            src_code = src_code.replace("MODEL_NAME", kernel_name)
            _basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")
            compile_wrapper = IndentedBuffer()
            compile_wrapper.writeline(f"async_compile.akg_auto_fallback({subs_name!r}, '''")
            compile_wrapper.splice(src_code, strip=True)
            compile_wrapper.writeline(f"''', kernel_meta={kernel_meta})")

            metadata_comment = f"# kernel path: {kernel_path}"
            origins, detailed_origins = get_kernel_metadata(mlir_kernel._snodes, wrapper)
            metadata_comment += "\n" + origins + "\n" + detailed_origins
            wrapper.define_kernel(
                kernel_name, compile_wrapper.getvalue(), metadata_comment
            )

            if metrics.is_metric_table_enabled("kernel_metadata"):
                metrics.log_kernel_metadata(kernel_name, kernel_path, src_code)
        
        return kernel_name
import os
from typing import Dict, List, Optional, Union

import torch
import torch.fx
from torch._dynamo.utils import counters
from torch._functorch.aot_autograd import get_aot_compilation_context, set_model_name
from torch._inductor import config, scheduler
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.codegen.simd import MultiKernel, SIMDKernel, SIMDKernelFeatures, code_hash, log
from torch._inductor.codegen.triton import FixedTritonConfig
from torch._inductor.codecache import get_path
from torch._inductor.scheduler import Scheduler
from torch._inductor.utils import get_fused_kernel_name, get_kernel_metadata
from torch._inductor.virtualized import V

from ... import config as anir_config
from ...npu.inductor_patch.lowering import map_strings_to_operators, merge_fx_graphs
from ...npu.utils import (
    MLIRProcessor,
    fold_expand,
    fx_graph_op_types,
    get_fx_graph_code,
    get_num_call_functions,
    npu_cast_to_prim_cast,
    parse_fx_example_inputs,
    scalarize_tensor_ops_on_scalars,
    to_folder,
)
from ...npu.codegen.meta_kernel import NpuMetaKernel, NpuMetaScheduling, create_fx_from_snodes_by_traced_graph


class NpuMlirKernel(NpuMetaKernel):
    def build_gm_with_prim_cast(self, gm):
        return npu_cast_to_prim_cast(gm)

    def codegen_kernel(self, name=None):
        code = IndentedBuffer()
        scalarize_tensor_ops_on_scalars(self._gm_with_prim_cast)

        set_model_name("MODEL_NAME")
        *_, model_name, _ = get_aot_compilation_context()

        from ..torch_mlir_patch import stateless_fx_import
        from torch_mlir.compiler_utils import run_pipeline_with_repro_report

        mlir_module = stateless_fx_import(
            self._gm_with_prim_cast,
            model_name=model_name,
            output_type=self.get_mlir_output_type(),
            import_symbolic_shape_expressions=False,
        )
        run_pipeline_with_repro_report(
            mlir_module,
            "builtin.module(torch-lower-to-backend-contract)",
            "Lowering TorchFX IR -> Torch Backend IR",
        )
        with mlir_module.context:
            for func in mlir_module.body.operations:
                if isinstance(func, torch_mlir.dialects.func.FuncOp):
                    func.attributes["torch.assume_strict_symbolic_shapes"] = torch_mlir.ir.UnitAttr.get()
        code.splice(f"{str(mlir_module)}")
        return code.getvalue()

    def call_kernel(self, name: str, node: Optional[torch.fx.Node] = None):
        wrapper = V.graph.wrapper_code
        call_args = self.get_call_args()
        for call_arg in call_args:
            if call_arg.startswith("_uwu_"):
                expression = map_strings_to_operators(call_arg)
                wrapper.writeline(f"{call_arg} = {expression}")
        if len(call_args) > 0:
            wrapper.generate_kernel_call(name, call_args)

    def codegen_debug_performance(self, fd):
        from ...npu.utils import generate_compiler_repro_string, generate_fake_inputs

        name_to_example_inputs = parse_fx_example_inputs(self._gm)
        call_args_str = ", ".join(list(name_to_example_inputs.keys()))
        fd.write(generate_compiler_repro_string(self._gm))
        fd.write("\n")
        fd.write("if __name__ == '__main__':\n")
        fd.write("    from torch._inductor.utils import print_performance\n")
        fd.write("    with torch.no_grad():\n")
        fd.write(generate_fake_inputs(name_to_example_inputs))
        fd.write("\n")
        fd.write(f"        fn = lambda: mod({call_args_str})\n")
        fd.write("        print_performance(fn, times=10, repeat=10)\n")


class NpuMlirScheduling(NpuMetaScheduling):
    meta_kernel_type = NpuMlirKernel

    def __init__(self, scheduler: Scheduler):
        super().__init__(scheduler)

    def _get_compile_api(self) -> str:
        return "mlir_auto_fallback"

    def _get_kernel_prefix(self) -> str:
        return "mlir"


    def _handle_auto_fallback_mode(self, compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment, mlir_kernel=None):
        _basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")
        compile_wrapper.writeline(f"async_compile.{self._get_compile_api()}({subs_name!r}, '''")
        compile_wrapper.splice(src_code, strip=True)
        compile_wrapper.writeline(f"''', kernel_meta={meta})")
        metadata_comment = f"# kernel path: {kernel_path}"
        origins, detailed_origins = get_kernel_metadata(mlir_kernel._snodes, wrapper)
        metadata_comment += "\n" + origins + "\n" + detailed_origins
        wrapper.define_kernel(name, compile_wrapper.getvalue(), metadata_comment)
        if config is not None and getattr(anir_config, "debug", False):
            pass

    def _handle_complete_fallback_mode(self, compile_wrapper, name, meta, wrapper, metadata_comment, mlir_kernel):
        compile_wrapper.writeline(f"async_compile.import_fx({name!r}, kernel_meta={meta})")
        metadata_comment = f'"""\n{mlir_kernel._gm.print_readable(print_output=False)}\n"""'
        wrapper.define_kernel(name, compile_wrapper.getvalue(), metadata_comment)

    def _handle_default_mode(self, compile_wrapper, src_code, name, subs_name, meta, wrapper, metadata_comment, mlir_kernel=None):
        compile_wrapper.writeline(f"async_compile.mlir({name!r}, '''")
        compile_wrapper.splice(src_code, strip=True)
        compile_wrapper.writeline(f"''', device_str='{V.graph.scheduler.current_device.type}')")
        metadata_comment = ""
        if anir_config.debug:
            with open(f"{anir_config.debug_dir}/fx_graph_runnable_{name}.py", "w") as fd:
                mlir_kernel.codegen_debug_performance(fd)
            comment = "related Nodes: " + "+".join(fx_graph_op_types(mlir_kernel._gm))
            metadata_comment = f"'''\nsource fx graph:\n{comment}\n{mlir_kernel._gm.print_readable(print_output=False)}\n'''"
        wrapper.define_kernel(name, compile_wrapper.getvalue(), metadata_comment)

    def _dump_fx_graph_for_fallback(self, mlir_kernel, device, graph_hash, kernel_name, compile_code):
        cache_root = os.getenv("TORCHINDUCTOR_CACHE_DIR")
        dump_path = os.path.join(cache_root, anir_config.traced_graph_cache, str(device.index), graph_hash)
        if not os.path.exists(dump_path):
            os.makedirs(dump_path, exist_ok=True)
            if anir_config.fallback_folder_expand:
                fold_expand(mlir_kernel._gm)
                to_folder(mlir_kernel._gm, dump_path, graph_hash=graph_hash, module_name=graph_hash)
            else:
                to_folder(mlir_kernel._gm, dump_path, graph_hash=graph_hash, module_name=graph_hash)

        if anir_config.fx_subgraph_dump_path is not None:
            subgraph_dump_path = os.path.join(anir_config.fx_subgraph_dump_path, str(device.index), kernel_name)
            os.makedirs(subgraph_dump_path, exist_ok=True)
            num_args = len(mlir_kernel._gm.code.split("forward(",)[1].split(")")[0].split(", ")) - 1
            if "kernel_code" in compile_code:
                pass
            fx_graph_code = get_fx_graph_code(
                mlir_kernel._gm.code,
                num_args,
                runnable=False,
                kernel_code=compile_code,
                kernel_name=kernel_name,
            )
            runnable_fx_graph_code = get_fx_graph_code(
                mlir_kernel._gm.code,
                num_args,
                runnable=True,
                kernel_code=compile_code,
                kernel_name=kernel_name,
            )
            with open(os.path.join(subgraph_dump_path, f"{kernel_name}.py"), "w") as f:
                f.write(fx_graph_code)
            with open(os.path.join(subgraph_dump_path, f"runnable_{kernel_name}.py"), "w") as f:
                f.write(runnable_fx_graph_code)

    # def codegen_node_schedule(self, kernel_features: SIMDKernelFeatures, nodes):
    #     node_schedule = kernel_features.node_schedule
    #     tiling = self.select_tiling(node_schedule, kernel_features.numel, kernel_features.reduction_numel)
    #     kernels = self.create_kernel_choices(kernel_features, [tiling], {"features": kernel_features})
    #     for kernel in kernels:
    #         super().codegen_node_schedule_with_kernel(node_schedule, kernel)
    #     MultiKernel.merge_workspaces_inplace(kernels)
    #     for kernel in kernels:
    #         V.graph.removed_buffers |= kernel.removed_buffers
    #         V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
    #         if not anir_config.traced_graph_cache:
    #             anir_config.traced_graph_cache = "traced_graph_cache"
    #         os.makedirs(os.path.join(os.getenv("TORCHINDUCTOR_CACHE_DIR"), anir_config.traced_graph_cache), exist_ok=True)
    #         traced_graph, call_args, compile_kwargs = create_fx_from_snodes_by_traced_graph(nodes, kernel)
    #         mlir_kernel = self.meta_kernel_type(traced_graph, nodes, call_args, **compile_kwargs)
    #         with V.set_kernel_handler(mlir_kernel):
    #             src_code = mlir_kernel.codegen_kernel()
    #         kernel_name = self.define_kernel(src_code, mlir_kernel, traced_graph)
    #         log.debug("Generating kernel code with kernel_name: %s", kernel_name)
    #         kernel.kernel_name = kernel_name
    #         kernel.code_hash = code_hash(src_code)
    #         kernel._call_args = mlir_kernel._call_args
    #         kernel._gm = mlir_kernel._gm
    #         kernel.num_outputs = mlir_kernel.num_outputs
    #         kernel.mutated_indices = mlir_kernel.mutated_indices
    #     del kernel

    #     final_kernel: Union[SIMDKernel, MultiKernel]
    #     if len(kernels) > 1:
    #         raise RuntimeError("MultiKernel not Implemented!")
    #     else:
    #         (final_kernel,) = kernels

    #     with V.set_kernel_handler(final_kernel):
    #         for node in kernel_features.scheduler_nodes():
    #             node.mark_run()

    #     self.codegen_comment(node_schedule)
    #     final_kernel.call_kernel(call_args, final_kernel.kernel_name)

    #     if config.nan_asserts:
    #         final_kernel.codegen_nan_check()
    #     if config.warn_mix_layout:
    #         final_kernel.warn_mix_layout(kernels[0].kernel_name)

    #     if (
    #         V.graph.wrapper_code.supports_intermediate_hooks
    #         and config.generate_intermediate_hooks
    #     ):
    #         live_outs = kernels[0].args.live_output_buffers()
    #         for node in kernel_features.scheduler_nodes():
    #             name = node.get_name()
    #             if name not in live_outs:
    #                 continue
    #             if node.node is None:
    #                 raise RuntimeError("assert node.node is not None")
    #             origin_node = node.node.get_origin_node()
    #             if origin_node is not None:
    #                 counters["inductor"]["intermediate_hooks"] += 1
    #                 V.graph.wrapper_code.writeline(f"run_intermediate_hooks({origin_node.name!r}, {name})")

    #     self.scheduler.free_buffers()

    # def codegen_node(self, node: Union[scheduler.SchedulerNode, object]):
    #     nodes: List[scheduler.SchedulerNode] = node.get_nodes()
    #     _, (numel, rnumel) = max(nodes, key=lambda x: int(x.is_reduction())).group
    #     node_schedule = self.generate_node_schedule(nodes, numel, rnumel)
    #     kernel_features = SIMDKernelFeatures(node_schedule, numel, rnumel)
    #     return self.codegen_node_schedule(kernel_features, nodes)

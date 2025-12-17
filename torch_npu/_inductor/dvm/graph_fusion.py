import torch
import copy
from torch.library import custom_op
from torch._inductor.virtualized import V
from torch._inductor.codegen.common import IndentedBuffer
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.tools_common import legalize_graph
from torch.fx.passes.utils.fuser_utils import topo_sort, fuse_as_graphmodule, erase_nodes
from torch._inductor import config as inductor_config
from .graph_build import TestOpSupport, DvmCodegenInterpreter
from .fx_pass import insert_promote_cast_by_pos_prims, insert_sum_fp32_prepost_cast_prims


class config:
    uncont_policy = "fuse"  # options: "unfuse", "trans_fuse", "fuse"


class _FusedMeta:
    def __init__(self, name, gm, input_nodes):
        def _is_dynamic(node):
            for s in node.meta['val'].shape:
                if isinstance(s, torch.SymInt) and s.node.is_symbolic():
                    return True
            return False
        self.gm = gm
        self.name = name
        self.dyn_shape = any(_is_dynamic(n) for n in input_nodes)

    def codegen(self):
        ib = IndentedBuffer()
        ib.splice(f'\n"""\n{self.gm.print_readable(print_output=False)}\n"""')
        if hasattr(V.debug, "filename"):
            dump_path = V.debug.filename("dvm_kernels.txt")
            ib.splice(
                f"@dvm.kernel(dyn_shape={self.dyn_shape}, dump_to_file=\"{dump_path}\")")
        else:
            ib.splice(f"@dvm.kernel(dyn_shape={self.dyn_shape})")
        ib.splice(f"def {self.name}(k):")
        use_view = config.uncont_policy == "fuse"
        cg = DvmCodegenInterpreter(self.gm, True, use_view)
        code = cg.run()
        ib.do_indent()
        ib.splice(code)
        return cg, ib.getvalue()


_fused_metas = {}


def _fused_run_stub(*args, **kwargs):
    assert (0)


def _fused_run_fake(*args, **kwargs):
    def _to_contiguous(t):
        return t if t.is_contiguous() else args[0].new_empty(t.shape, dtype=t.dtype)
    meta = _fused_metas[args[-1]]
    out = meta.gm.forward(*args[:-1])
    if len(out) == 1:
        return _to_contiguous(out[0])
    else:
        return tuple(_to_contiguous(t) for t in out)


class GraphFusionPartitioner(CapabilityBasedPartitioner):
    fused_op_map_ = {}
    fused_id_ = 0

    def partition_and_fuse(self) -> torch.fx.GraphModule:
        partitions = self.propose_partitions()
        partition_nodes = []
        # Todo
        for partition in partitions:
            for node in partition.nodes:
                partition_nodes.append({node})
        for partition in partition_nodes:
            fused_id = self.fused_id_
            self.fused_id_ += 1
            fused_name = f"dvm_graph_fused_{fused_id}"
            sorted_nodes = topo_sort(list(partition))
            sub_gm, orig_inputs, orig_outputs = fuse_as_graphmodule(
                self.graph_module,
                sorted_nodes,
                fused_name,
                partition,
                always_return_tuple=True
            )
            insert_promote_cast_by_pos_prims(sub_gm)
            insert_sum_fp32_prepost_cast_prims(sub_gm)
            _fused_metas[fused_id] = _FusedMeta(
                fused_name, sub_gm, orig_inputs)
            input_len, output_len = len(orig_inputs), len(orig_outputs)
            input_schema = ", ".join(
                [f"Tensor x{i}" for i in range(input_len)])
            output_schema = "Tensor" if output_len == 1 else f'({"Tensor, " * (output_len - 1)}Tensor)'
            schema = f"({input_schema}, int fused_id) -> {output_schema}"
            op_def = f"{input_len}_{output_len}"
            if op_def in self.fused_op_map_:
                custom = self.fused_op_map_[op_def]
            else:
                custom = custom_op("dvm::fused_graph_" + op_def, _fused_run_stub,
                                   mutates_args=(), device_types="npu", schema=schema)
                custom.register_fake(_fused_run_fake)
                self.fused_op_map_[op_def] = custom
            args = list(orig_inputs)
            args.append(fused_id)
            new_node = self.graph_module.graph.call_function(
                custom._opoverload, tuple(args), None)
            if output_len == 1:
                orig_outputs[0].replace_all_uses_with(new_node)
                new_node.meta = copy.copy(orig_outputs[0].meta)
            else:
                for i, orig_output in enumerate(orig_outputs):
                    proxy_out = torch.fx.Proxy(
                        new_node)[i].node  # type: ignore[index]
                    proxy_out.meta = copy.copy(orig_output.meta)
                    orig_output.replace_all_uses_with(proxy_out)
                new_node.meta = tuple(copy.copy(orig_output.meta)
                                      for orig_output in orig_outputs)
            erase_nodes(self.graph_module, sorted_nodes)
        # topological sort original gm with newly created sub_gm
        legalize_graph(self.graph_module)
        return self.graph_module


def dvm_graph_fusion(graph: torch.fx.Graph):
    gm = graph.owning_module
    dvm_support = TestOpSupport(
        config.uncont_policy != "trans_fuse" and config.uncont_policy != "fuse")
    fusion_part = GraphFusionPartitioner(
        gm, dvm_support, allows_single_node_partition=True)
    fusion_part.partition_and_fuse()


def _dvm_generate_fallback_kernel(self, fallback_kernel, args):
    if not fallback_kernel.op_overload._name.startswith("dvm::fused_graph_"):
        self.generate_extern_kernel_alloc(fallback_kernel, args)
        return
    meta = _fused_metas.pop(int(args[-1]))
    cg, code = meta.codegen()
    self.header.splice(code)
    buf_name = fallback_kernel.get_name()
    args_list = args[:-1]
    for i, no_trans in enumerate(cg.cont_flag_input):
        if not no_trans:
            args_list[i] += ".contiguous()"
    for i, trans in enumerate(cg.need_trans_input):
        if trans:
            args_list[i] += ".mT"
    self.writeline(f"{buf_name} = {meta.name}({', '.join(args_list)})")
    self.add_import_once(f"from torch_npu._inductor import dvm")


def _dvm_graph_fusion_patch():
    from torch._inductor.codegen.wrapper import PythonWrapperCodegen
    PythonWrapperCodegen.generate_fallback_kernel = _dvm_generate_fallback_kernel
    inductor_config.post_grad_custom_post_pass = dvm_graph_fusion


_dvm_graph_fusion_patch()

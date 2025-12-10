import os
import torch

from torch._inductor.codegen.simd import code_hash, SIMDKernel
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.utils import get_fused_kernel_name
from torch._inductor import config
from torch._inductor.virtualized import V
from torch._inductor.scheduler import WhyNoFuse
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir import config as anir_config
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.utils import (
    to_folder,
    get_num_call_functions,
)
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.codegen.wrapper import (
    NpuMlirWrapperCodeGen,
)
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir import codecache
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.codegen.mlir import (
    NpuMlirKernel,
    NpuMlirScheduling,
)
from .graph_build import DvmCodegenInterpreter, DVM_SUPPORT_TYPE
from .decomp import patch_decomp

aten = torch.ops.aten
prims = torch.ops.prims
quantized = torch.ops.quantized
_quantized = torch.ops._quantized

config.allow_buffer_reuse = False


anir_config.GENERATE_LIST = [
    aten.mul,
    aten.add,
    aten.sqrt,
    aten.relu,
    aten.sub,
    aten.div,
    aten.view,
    aten.expand,
    aten.exp,
    aten.abs,
    aten.reciprocal,
    aten.where,
    aten.neg,
    aten.tanh,
    aten.eq,
    aten.lt,
    aten.le,
    aten.ge,
    aten.gt,
    aten.eq,
    aten.sum,
    aten.mean,
    aten.rsqrt,
    aten.var_mean,
    aten.full,
    prims.convert_element_type,
    torch.ops.npu.npu_dtype_cast,
    torch.ops.npu.npu_dtype_cast_backward,
    torch.ops.npu._npu_dtype_cast,
    torch.ops.npu._npu_dtype_cast_backward,
]


def _codegen_dvm_kernel(self, Name=None):
    def is_node_dvm_supported(node):
        if node.op in ("call_function", "placeholder"):
            meta = node.meta["val"]
            if isinstance(meta, torch._subclasses.FakeTensor):
                return meta.dtype in DVM_SUPPORT_TYPE
        return True

    if all(is_node_dvm_supported(node) for node in self._gm.graph.nodes):
        self.dvm_codegen = DvmCodegenInterpreter(self._gm, outside_kernel=False)
        return self.dvm_codegen.run().getvalue()
    else:
        self.dvm_codegen = None
        return self._gm.print_readable(print_output=False)


def _define_dvm_kernel(self, src_code, mlir_kernel, traced_graph, mode=None):
    kernel_key = (src_code, tuple(mlir_kernel.non_contiguous_indices))
    wrapper = V.graph.wrapper_code

    if kernel_key in wrapper.src_to_kernel:
        kernel_name = wrapper.src_to_kernel[kernel_key]
    else:
        fused_kernel_name = "dvm_" + get_fused_kernel_name(
            mlir_kernel._snodes, config.triton.descriptive_names
        )
        kernel_suffix = V.graph.wrapper_code.next_kernel_suffix()
        kernel_name = "_".join([fused_kernel_name, kernel_suffix])

        traced_graph_hash = code_hash(
            traced_graph.print_readable(print_output=False) + kernel_name
        )

        kernel_info = {}

        wrapper.src_to_kernel[kernel_key] = kernel_name
        current_device = V.graph.get_current_device_or_throw()

        compile_wrapper = IndentedBuffer()
        if (
            mlir_kernel.dvm_codegen is None
            or kernel_name in anir_config.force_fallback_kernel_names
        ):
            num_call_functions = get_num_call_functions(mlir_kernel._gm)
            kernel_meta = {
                "device_str": current_device.type,
                "device_index": current_device.index,
                "num_outputs": mlir_kernel.num_outputs,
                "non_contiguous_indices": mlir_kernel.non_contiguous_indices,
                "dynamic": mlir_kernel._is_dynamic,
                "mutated_indices": mlir_kernel.mutated_indices,
                "traced_graph_cache": anir_config.traced_graph_cache,
                "traced_graph_hash": traced_graph_hash,
                "num_call_functions": num_call_functions,
                **kernel_info,
            }
            compile_wrapper.writeline(
                f"async_compile.import_fx({kernel_name!r}, kernel_meta={kernel_meta})"
            )
            metadata_comment = (
                f'"""\n{mlir_kernel._gm.print_readable(print_output=False)}\n"""'
            )
            wrapper.define_kernel(
                kernel_name, compile_wrapper.getvalue(), metadata_comment
            )
            dump_path = os.path.join(
                os.getenv("TORCHINDUCTOR_CACHE_DIR"),
                anir_config.traced_graph_cache,
                str(current_device.index),
                traced_graph_hash,
            )
            if not os.path.exists(dump_path):
                os.makedirs(dump_path, exist_ok=True)
                to_folder(
                    mlir_kernel._gm,
                    dump_path,
                    graph_hash=traced_graph_hash,
                    module_name=traced_graph_hash,
                )
        else:
            out_indices = mlir_kernel.non_contiguous_indices.get("outputs")
            num_inputs = len(mlir_kernel.dvm_codegen.cont_flag_input)
            contiguity_flags = mlir_kernel.dvm_codegen.cont_flag_input + [
                i not in out_indices
                for i in range(num_inputs, num_inputs + mlir_kernel.num_outputs)
            ]
            kernel_meta = {
                "kernel_name": fused_kernel_name,
                "kernel_fullname": kernel_name,
                "contiguity_flags": contiguity_flags,
            }
            func_wrapper = IndentedBuffer()
            func_name = kernel_name + "_build"
            func_wrapper.splice(
                f'"""\n{mlir_kernel._gm.print_readable(print_output=False)}\n"""'
            )
            func_wrapper.splice(f"def {func_name}():")
            func_wrapper.do_indent()
            func_wrapper.splice(src_code)
            compile_wrapper.writeline(
                f"DvmCompilerKernel({func_name}(), kernel_meta={kernel_meta})"
            )
            wrapper.define_kernel(
                kernel_name, compile_wrapper.getvalue(), func_wrapper.getvalue()
            )

    return kernel_name


def _write_dvm_header(self) -> None:
    self.header.splice(
        f"""
            from ctypes import c_void_p, c_long
            import torch
            import torch_npu
            import math
            import random
            import os
            import tempfile
            from math import inf, nan
            from torch._inductor.hooks import run_intermediate_hooks
            from torch._inductor.utils import maybe_profile
            from torch._inductor.codegen.memory_planning import _align as align

            from torch import device, empty_strided
            from {codecache.__name__} import CustomAsyncCompile
            from torch._inductor.select_algorithm import extern_kernels
            from torch._inductor.codegen.multi_kernel import MultiKernelCall
            from torch.utils._sympy.functions import FloatTrueDiv
            from torch.utils._sympy.functions import IntTrueDiv
            from torch_npu._inductor import dvm
            from torch_npu._inductor.dvm import KernelKind
            from torch_npu._inductor.dvm.graph_build import DvmCompilerKernel


            aten = torch.ops.aten
            inductor_ops = torch.ops.inductor
            assert_size_stride = torch._C._dynamo.guards.assert_size_stride
            empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
            empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
            alloc_from_pool = torch.ops.inductor._alloc_from_pool
            reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
            async_compile = CustomAsyncCompile()

        """
    )


def _dvm_can_fuse_vertical(self, node1, node2):
    _, (numel1, rnumel1) = node1.group
    _, (numel2, rnumel2) = node2.group
    why = WhyNoFuse(node1, node2)

    if node1.is_reduction():
        return False

    if not node2.is_reduction():
        return numel1 == numel2 and rnumel1 == rnumel2
    else:
        assert rnumel1 == 1 and rnumel2 != 1
        if numel1 == numel2 * rnumel2:
            if not all(
                SIMDKernel.is_compatible((numel2, rnumel2), n.get_ranges())
                for n in node1.get_nodes()
            ):
                why("nodes numel/rnumel incompatibility")
                return False

            return True
        if numel1 != numel2:
            why("nodes numel incompatibility")
        return numel1 == numel2


def _dvm_can_fuse_horizontal(self, node1, node2):
    # Todo
    return False


patch_decomp()
NpuMlirWrapperCodeGen.write_header = _write_dvm_header
NpuMlirKernel.codegen_kernel = _codegen_dvm_kernel
NpuMlirScheduling.can_fuse_horizontal = _dvm_can_fuse_horizontal
NpuMlirScheduling.can_fuse_vertical = _dvm_can_fuse_vertical
NpuMlirScheduling.define_kernel = _define_dvm_kernel

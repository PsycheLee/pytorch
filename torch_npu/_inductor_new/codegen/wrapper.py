"""NPU-specific wrapper codegen."""

import logging
from typing import Optional

from torch._inductor import config
from torch._inductor.codegen.wrapper import (
    PythonWrapperCodegen,
    SubgraphPythonWrapperCodegen,
    SymbolicCallArg,
    pexpr,
)
from torch._inductor.utils import cache_on_self
from torch._inductor.virtualized import V
from torch._inductor.ir import GraphPartitionSignature

logger = logging.getLogger(__name__)


class NPUWrapperCodegen(PythonWrapperCodegen):
    """
    NPU wrapper codegen that extends PythonWrapperCodegen.

    Handles NPU-specific stream conversion for triton kernel launch.
    """

    def __init__(self):
        super().__init__()
        logger.debug("NPU new backend: NPUWrapperCodegen initialized")

    @staticmethod
    def create(
        is_subgraph: bool,
        subgraph_name: str,
        parent_wrapper: PythonWrapperCodegen,
        partition_signatures: Optional[GraphPartitionSignature] = None,
    ):
        if is_subgraph:
            return SubgraphPythonWrapperCodegen(subgraph_name, parent_wrapper, partition_signatures)
        return NPUWrapperCodegen()

    _npu_libdevice_import = (
        "from torch_npu._inductor_new.runtime.triton_helpers import libdevice, math as tl_math"
    )

    @cache_on_self
    def write_triton_header_once(self) -> None:
        super().write_triton_header_once()
        # Replace CUDA libdevice import with NPU CANN libdevice
        if config.triton.autotune_at_compile_time:
            self.kernel_autotune_calls.splice(self._npu_libdevice_import)
        if not V.graph.cpp_wrapper:
            self.imports.splice(self._npu_libdevice_import)

    def define_kernel(
        self,
        kernel_name,
        kernel_body,
        metadata=None,
        gpu=True,
        cpp_definition=None,
    ):
        # Replace CUDA libdevice import with NPU CANN libdevice
        kernel_body = kernel_body.replace(
            "from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math",
            self._npu_libdevice_import,
        )
        super().define_kernel(kernel_name, kernel_body, metadata, gpu, cpp_definition)

    # generate numel expr for range_tree_node
    def generate_node_numel_expr(self, kernel_name: str, node, numel_expr):
        expr = f"{kernel_name}_{node.name}_numel"
        self.writeline(f"{expr} = {pexpr(numel_expr)}")
        return SymbolicCallArg(expr, numel_expr)

    # don't assert
    def codegen_input_size_asserts(self) -> None:
        pass

    def codegen_device_copy(self, src, dst, non_blocking: bool):
        # NPU requires explicit copy for constant tensors from CPU to NPU.
        # GPU backend's .copy_() works for GPU tensors, but NPU constant
        # tensors stay on CPU and cause ValueError when passed to Triton.
        # This override ensures the copy is explicit and NPU-aware.
        self.writeline(f"{dst}.copy_({src}, {non_blocking})")

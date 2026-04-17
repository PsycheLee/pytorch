"""NPU-specific wrapper codegen."""

import logging
from typing import Optional

from torch._inductor import config
from torch._inductor.codegen.wrapper import (
    PythonWrapperCodegen,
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
            return super().create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures)
        return NPUWrapperCodegen()

    @cache_on_self
    def write_triton_header_once(self) -> None:
        super().write_triton_header_once()
        if config.triton.autotune_at_compile_time:
            self.kernel_autotune_calls.splice(
                "import torch_npu._inductor.runtime.triton_heuristics as triton_heuristics"
            )
        if not V.graph.cpp_wrapper:
            self.imports.splice(
                "import torch_npu._inductor.runtime.triton_heuristics as triton_heuristics"
            )

    # generate numel expr for range_tree_node
    def generate_node_numel_expr(self, kernel_name: str, node, numel_expr):
        expr = f"{kernel_name}_{node.name}_numel"
        self.writeline(f"{expr} = {pexpr(numel_expr)}")
        return SymbolicCallArg(expr, numel_expr)

    # don't assert
    def codegen_input_size_asserts(self) -> None:
        pass

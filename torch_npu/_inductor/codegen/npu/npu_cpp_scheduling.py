import logging
from typing import cast, List, Optional, Sequence, Set
import itertools
import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.codecache import code_hash, get_path
from torch._inductor.ir import Buffer, ComputedBuffer, Pointwise
from torch._inductor.scheduler import (
    BaseSchedulerNode,
    BaseScheduling,
    Scheduler,
    FusedSchedulerNode,
    SchedulerNode,
    WhyNoFuse,
    MemoryDep,
)
from torch._inductor.utils import (
    get_fused_kernel_name,
    get_kernel_metadata,
    Placeholder,
    sympy_product,
)
from torch._inductor.virtualized import V
from torch._inductor.codegen.common import BackendFeature, IndentedBuffer
from torch.utils._ordered_set import OrderedSet

from .npu_kernel import NPUTemplateBuffer
from ... import config as npu_config
from ...lowering import _init_set

log = logging.getLogger("torch._inductor")
aten = torch.ops.aten

_relu_overload_set = set()
_init_set([aten.relu], _relu_overload_set)


class WhyNoFuseNames(WhyNoFuse):
    def __init__(self, name1: str, name2: str) -> None:
        self.name1 = name1
        self.name2 = name2


class NPUCPPScheduling(BaseScheduling):
    """
    Partial Scheduling implementation for NPU C++ Kernels.
    This class is intended to be used in combination with TritonScheduling,
    and delegated to by NPUCombinedScheduling.

    It handles fusion decisions and NPU C++ specific template code generation.
    """

    @classmethod
    def get_backend_features(cls, device) -> OrderedSet[BackendFeature]:
        return OrderedSet()

    def group_fn(self, sizes):
        return tuple(V.graph.sizevars.simplify(sympy_product(s)) for s in sizes)

    @staticmethod
    def is_npu_cpp_template(node: BaseSchedulerNode) -> bool:
        return isinstance(node, SchedulerNode) and isinstance(
            node.node, NPUTemplateBuffer
        )
    
    def is_npu_cpp_fused_template(self, node: BaseSchedulerNode) -> bool:
        return isinstance(node, FusedSchedulerNode) and self.is_npu_cpp_template(node)

    def can_fuse_vertical(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        if self.is_npu_cpp_template(node1) and isinstance(node2, BaseSchedulerNode):
            assert node1.node, "node1.node should not be None"
            return self._can_fuse_epilogue_impl(
                cast(NPUTemplateBuffer, node1.node),
                [],
                node2,  # type: ignore[arg-type]
            )
        elif self.is_npu_cpp_fused_template(node1) and isinstance(
            node2, BaseSchedulerNode
        ):
            assert node1.node, "node1.node should not be None"
            assert node2.node, "node2.node should not be None"
            fnode1 = cast(FusedSchedulerNode, node1)
            return self._can_fuse_eplilogue_impl(
                fnode1.get_template_node(),  # type: ignore[arg-type]
                self._unwrap_epilogue_nodes(fnode1),
                node2,  # type: ignore[arg-type]
            )
        
        return False

    def define_kernel(self, src_code: str, node_schedule) -> str:
        wrapper = V.graph.wrapper_code
        if src_code in wrapper.src_to_kernel:
            kernel_name = wrapper.src_to_kernel[src_code]
        else:
            fused_name = (
                get_fused_kernel_name(node_schedule, config.triton.descriptive_names)
                if config.triton.descriptive_names
                else ""
            )
            kernel_name = "_".join(["npu", fused_name, wrapper.next_kernel_suffix()])
            # use the original src_code as the key
            wrapper.src_to_kernel[src_code] = kernel_name
            src_code = src_code.replace("KERNEL_NAME", kernel_name)

            _, _, kernel_path = get_path(code_hash(src_code), "py")

            compile_wrapper = IndentedBuffer()
            compile_wrapper.writeline("async_compile.npu(r'''")
            compile_wrapper.splice(src_code, strip=True)
            is_mix = False
            for node in node_schedule:
                if isinstance(node, SchedulerNode) and isinstance(node.get_template_node(), NPUTemplateBuffer):
                    is_mix = node.get_template_node().is_mix
                    break
            compile_wrapper.writeline(
                f"''', 'so', aot_compile={str(V.graph.aot_mode)}, is_mix={str(is_mix)})"
            )

            metadata_comment = f"# kernel path: {kernel_path}"
            origins, detailed_origins = get_kernel_metadata(node_schedule, wrapper)
            metadata_comment += "\n" + origins + "\n" + detailed_origins
            wrapper.define_kernel(
                kernel_name, compile_wrapper.getvalue(), metadata_comment
            )
        return kernel_name

    def codegen_template(
        self,
        template_node: BaseSchedulerNode,
        epilogue_nodes: Sequence[BaseSchedulerNode],
        prologue_nodes: Sequence[BaseSchedulerNode],
    ):
        """
        Codegen a NPU template, possibly with fused epilogues
        """
        counters["inductor"]["npu_epilogue_fusion_counter"] += len(epilogue_nodes)
        assert self.is_npu_cpp_template(
            template_node
        ), "Template node passed to NPUScheduler.codegen_template must be a SchedulerNode that wraps a NPUTemplateBuffer"
        template_node = cast(SchedulerNode, template_node)
        _, (numel, rnumel) = template_node.group
        assert rnumel == 1
        ctb: NPUTemplateBuffer = cast(NPUTemplateBuffer, template_node.node)
        epilogue_ir_nodes: List[Buffer] = [n.node for n in epilogue_nodes]  # type: ignore[misc]
        assert all(isinstance(n, ComputedBuffer) for n in epilogue_ir_nodes), (
            "Epilogue nodes must all be instances of ir.ComputedBuffer"
        )
        kernel, render = ctb.make_kernel_render(
            ctb, epilogue_nodes=epilogue_nodes
        )
        with kernel:
            for node in [template_node, *epilogue_nodes]:
                node.mark_run()
            
            # typically there is a codegen pass which runs after mark_run
            # for this kernel we've already generated the C++ code, but we still
            # need to let the kernel know about loads/stores that occur in the fused
            # kernel for memory planning to properly optimize allocations
            ctb.emulate_store_fn()
            
        with V.set_kernel_handler(kernel):
            src_code = render()
            node_schedule = [template_node, *epilogue_nodes]
            kernel_name = self.define_kernel(src_code, node_schedule)

        # debug printing values of intermediate tensors
        _, call_args, arg_signatures, _ = kernel.args.python_argdefs()
        debug_printer_manager = V.graph.wrapper_code.debug_printer
        debug_printer_manager.set_printer_args(
            call_args, kernel_name, arg_signatures, kernel
        )
        with debug_printer_manager:
            kernel.call_kernel(kernel_name, ctb)

        V.graph.removed_buffers |= kernel.removed_buffers
        self.free_buffers_in_scheduler()

    def fuse(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> FusedSchedulerNode:
        template_nodes = [node for node in node1.get_nodes() if node.is_template()]
        assert len(template_nodes) == 1
        template_node = template_nodes[0]
        assert len(template_node.read_writes.writes) == 1
        write = next(iter(template_node.read_writes.writes))
        assert isinstance(write, MemoryDep)
        node2.read_writes.reads = node2.read_writes.writes
        nodes = list(itertools.chain(node1.get_nodes(), node2.get_nodes()))
        node2.outputs.clear()
        node2.outputs_by_name.clear()
        return FusedSchedulerNode(node1.scheduler, nodes)

    @staticmethod
    def _unwrap_epilogue_nodes(
        fused_node: FusedSchedulerNode,
    ) -> List[BaseSchedulerNode]:
        nodes = fused_node.get_nodes()
        template_node = fused_node.get_template_node()
        assert all(n.node is not None for n in nodes), (
            "All epilogue nodes should have an IRNode"
        )
        return cast(
            list[BaseSchedulerNode], [n for n in nodes if n.node is not template_node]
        )

    def _can_fuse_epilogue_impl(
        self,
        npu_template_buffer: NPUTemplateBuffer,
        existing_epilogue_nodes: List[BaseSchedulerNode],
        node_to_fuse: BaseSchedulerNode,
    ) -> bool:
        """
        Check if the given node can be fused with the epilogue. At the moment, Kernels
        support fusion with Pointwise operations, wrapped in (named) ComputedBuffer nodes.

        Args:
            npu_template_buffer: A NPUTemplateBuffer object representing the NPU template and its result buffer
            existing_epilogue_nodes: List[SchedulerNode]: The list of already fused epilogue nodes.
            node_to_fuse: The SchedulerNode node to be checked if it can be fused with the epilogue.
        Returns:
            - bool: True if the given node can be fused with the epilogue, False otherwise.
        """

        why = WhyNoFuseNames(npu_template_buffer.get_name(), node_to_fuse.get_name())
        scheduler_nodes_to_fuse = node_to_fuse.get_nodes()

        assert isinstance(npu_template_buffer, NPUTemplateBuffer)
        assert len(existing_epilogue_nodes) == 0  # not support chain-based epilogue fusion yet

        if isinstance(node_to_fuse, FusedSchedulerNode):
            return False

        # Checks on constituent nodes
        for s_node in scheduler_nodes_to_fuse:
            node = s_node.node

            if not isinstance(node, ComputedBuffer):
                why(f"{node} is not a ComputedBuffer")
                return False
            elif not isinstance(node.data, Pointwise):
                why(f"{node} is not a PointWise op")
                return False
            elif not node.get_computed_buffer_name():  # type: ignore[attr-defined]
                why(f"{node} does not have a computed buffer name")
                return False
            
            name = node.get_computed_buffer_name()  # type: ignore[attr-defined]
            # dtype can differ, and strides can differ as long as they are broadcastable
            if node.get_size() != npu_template_buffer.get_size():
                why(
                    f"{name}'s size: {node.get_size()} differs from {npu_template_buffer.get_name()}'s \
                        size: {npu_template_buffer.get_size()}"
                )
                return False
            
        assert len(
            existing_epilogue_nodes
        ) or npu_template_buffer.get_name() in OrderedSet(
            [rd.name for rd in node_to_fuse.read_writes.reads]
        ), "First epilogue node must read from npu template buffer"

        if node_to_fuse.has_aliasing_or_mutation():
            why(f"{node_to_fuse.get_name()} has aliasing or mutation")
            return False
        elif node_to_fuse.is_reduction():
            why(
                f"{node_to_fuse.get_name()} is a reduction which is not yet supported"
            )
            return False
        elif (
            not npu_config.npu.catlass_epilogue_fusion_enable
            or not config.epilogue_fusion
        ):
            why("catlass epilogue fusion is not enabled")
            return False
        elif not npu_template_buffer.supports_epilogue_fusion:
            why("epilogue fusion is not supported on current gemm ops")
            return False
        
        try:
            self._check_impl(node_to_fuse)
        except NotImplementedError as e:
            why(f"Cannot fuse epilogue node {node_to_fuse} into {npu_template_buffer.name}")
            return False
        
        return True

    @staticmethod
    def _check_impl(node_to_fuse: BaseSchedulerNode) -> Optional[bool]:
        fuse_ops = [op.target for op in node_to_fuse.node.origins]
        for fuse_op in fuse_ops:
            if fuse_op not in _relu_overload_set:
                raise NotImplementedError(f"Not support {fuse_op} epilogue for NPUTemplate")
        return True

from typing import Any, Optional


import torch
import torch.utils._pytree as pytree
from torch.fx.node import Argument, Target
from torch.fx.passes.operator_support import OperatorSupportBase
from torch._inductor.utils import IndentedBuffer
from torch._subclasses import FakeTensor
from .op_emitter import (
    DVM_OP_REGISTRY,
    GRAPH_FUSION_SUPPORT_OP,
)
from .fx_pass import annotate_mm_transpose_flags
from . import config as dvm_config

aten = torch.ops.aten

DVM_SUPPORT_TYPE = [
    torch.bfloat16,
    torch.float16,
    torch.bool,
    torch.float32,
    torch.int32,
]


def is_fx_dynamic(graph):
    for node in graph.graph.nodes:
        if node.op == "placeholder" or node.op == "call_function":
            if isinstance(node.meta["val"], torch.Tensor):
                if any(isinstance(dim, torch.SymInt) for dim in node.meta["val"].shape):
                    return True
            elif isinstance(node.meta["val"], (torch.SymInt, torch.SymFloat)):
                return True
    return False


class DvmCompilerKernel:
    def __init__(self, kernel, kernel_meta):
        self.kernel = kernel
        self.dynamic = kernel_meta.get("dynamic")
        self.kernel.set_kernel_info(
            kernel_meta.get("kernel_name"),
            kernel_meta.get("kernel_fullname"),
            kernel_meta.get("contiguity_flags"),
        )
        self.kernel.setup()

    def run(self, *args, **kwargs):
        self.kernel(*args)


class DvmCodegenInterpreter(torch.fx.Interpreter):
    def __init__(
        self,
        gm: torch.fx.GraphModule,
        outside_kernel=False,
    ):
        super().__init__(gm)
        self.code = IndentedBuffer()
        self.is_mix_kernel = annotate_mm_transpose_flags(gm)
        self.is_dynamic = is_fx_dynamic(gm)
        if not outside_kernel:
            self.code.splice(
                f"k = dvm.create_kernel(ktype=KernelKind.VECTOR, dyn_shape={self.is_dynamic})"
            )
        self.current_node = None
        self.cont_flag_input = []
        self.need_trans_input = []
        self.use_view = dvm_config.uncont_policy == "fuse"

    def run_node(self, n: torch.fx.Node) -> Argument:
        self.current_node = n
        expr = super().run_node(n)
        if n.op == "output":
            for _expr in pytree.tree_leaves(expr):
                self.code.splice(f"{_expr}")
        else:
            self.code.splice(f"{n} = {expr}")
        return f"{n}"

    def run(
        self,
        *args,
        initial_env: Optional[dict[torch.fx.Node, Any]] = None,
        enable_io_processing: bool = True,
    ) -> Any:
        super().run(args, initial_env, enable_io_processing)
        self.code.splice("return k")
        return self.code

    def placeholder(
        self, target: "Target", args: tuple[Argument], kwargs: dict[str, Any]
    ) -> Any:
        meta = self.current_node.meta
        val = meta["val"]
        if isinstance(val, torch.SymInt):
            self.cont_flag_input.append(True)
            return "k.intref()"
        elif isinstance(val, torch.SymFloat):
            self.cont_flag_input.append(True)
            return "k.floatref()"
        
        is_contiguous = val.is_contiguous()
        shape, stride, dtype = val.shape, val.stride(), val.dtype
        is_symbolic = any(
            isinstance(s, torch.SymInt) and s.node.is_symbolic() for s in shape
        )
        need_trans = not is_contiguous and (
            not self.use_view
            or (not is_symbolic and (stride[-1] != 1 or shape[-1] == 1))
        )
        shape = [-1 if isinstance(s, torch.SymInt) else s for s in shape]
        stride = [-1 if isinstance(s, torch.SymInt) else s for s in stride]
        self.need_trans_input.append(meta.get("trans", False))
        if self.is_mix_kernel:
            if meta.get("trans", False):
                self.cont_flag_input.append(True)
                shape[-1], shape[-2] = shape[-2], shape[-1]
                return f"k.load({shape}, {dtype})"
            else:
                self.cont_flag_input.append(is_contiguous)
                return f"k.load({shape}, {dtype})"
        else:
            self.cont_flag_input.append(not need_trans)
            if is_contiguous or need_trans:
                return f"k.load({shape}, {dtype})"
            else:
                return f"k.view_load({shape}, {stride}, {dtype})"

    def call_function(
        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        if target not in DVM_OP_REGISTRY:
            raise NotImplementedError(f"{target} not implemented in DVM")
        func, _ = DVM_OP_REGISTRY.get(target)
        meta = self.current_node.meta

        if target in (aten.mm.default, aten.bmm.default):
            args = (*args, meta.get("trans_a", False), meta.get("trans_b", False))

        elif target is aten.addmm.default:
            args = (
                *args,
                meta.get("trans_a", False),
                meta.get("trans_b", False),
                meta.get("use_bias", False),
            )
        return func(*args, **kwargs)

    def output(
        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        outs = super().output(target, args, kwargs)

        def codegen(out, node):
            if isinstance(node, torch.fx.Node):
                return f"k.store({out}, {node.meta['val'].dtype})"
            return ""

        return pytree.tree_map(codegen, outs, self.current_node.args[0])


class DvmOpSupport(OperatorSupportBase):
    def is_node_supported(self, submodules, node):
        if node.op == "call_function" and node.target in GRAPH_FUSION_SUPPORT_OP:
            _, rule = DVM_OP_REGISTRY.get(node.target)
            return rule(node)
        return False

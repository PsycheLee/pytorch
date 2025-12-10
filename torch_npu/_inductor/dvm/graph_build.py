import torch

import functools
from torch.fx.passes.operator_support import OperatorSupportBase
from torch._inductor.utils import IndentedBuffer
from torch.fx.node import Argument, Target
from typing import Any, Optional
from .op_emitter import DVM_OP_REGISTRY
import torch.utils._pytree as pytree
from torch_npu._C import NDObject, Kernel

aten = torch.ops.aten

DVM_SUPPORT_TYPE = [
    torch.bfloat16,
    torch.float16,
    torch.bool,
    torch.float32,
    torch.int32,
]


def promote_type(fn):
    @functools.wraps(fn)
    def wrapper(self, *args):
        need_cast_back = False

        def maybe_cast_arg(x):
            nonlocal need_cast_back
            if isinstance(x, NDObject) and self.get_dtype(x) == torch.bfloat16:
                need_cast_back = True
                return self.cast(x, torch.float32)
            return x

        new_args = tuple(maybe_cast_arg(a) for a in args)

        out = fn(self, *new_args)

        if need_cast_back:
            out = self.cast(out, torch.bfloat16)

        return out

    return wrapper


not_support_bf16_ops = [
    "sqrt",
    "abs",
    "log",
    "exp",
    "reciprocal",
    "logical_not",
    "round",
    "floor",
    "ceil",
    "trunc",
    "equal",
    "not_equal",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
    "add",
    "sub",
    "mul",
    "div",
    "pow",
    "maximum",
    "minimum",
    "logical_and",
    "logical_or",
    "select",
    "sum",
    "max",
    "min",
]


for name in not_support_bf16_ops:
    if hasattr(Kernel, name):
        setattr(Kernel, name, promote_type(getattr(Kernel, name)))

class DvmCompilerKernel:
    def __init__(
        self,
        kernel,
        kernel_meta
    ):
        self.kernel = kernel
        self.dynamic = kernel_meta.get("dynamic")
        self.kernel.set_kernel_info(kernel_meta.get('kernel_name'), kernel_meta.get(
            'kernel_fullname'), kernel_meta.get("contiguity_flags"))
        if not self.dynamic:
            self.kernel.codegen()

    def run(self, *args, **kwargs):
        self.kernel.run(*args)


class DvmCodegenInterpreter(torch.fx.Interpreter):
    def __init__(self, gm: torch.fx.GraphModule, outside_kernel=False, use_view=False, dynamic=False):
        super().__init__(gm)
        self.code = IndentedBuffer()
        if not outside_kernel:
            if dynamic:
                self.code.splice("k = DynKernel(KernelType.kDynShape)")
            else:
                self.code.splice("k = Kernel(KernelType.kStaticShape)")
        self.current_node = None
        self.cont_flag_input = []
        self.use_view = use_view

    def run_node(self, n: torch.fx.Node) -> Argument:
        self.current_node = n
        expr = super().run_node(n)
        if n.op == "output":
            for _expr in expr:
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
        super().run(args,initial_env,enable_io_processing)
        self.code.splice("return k")
        return self.code

    def placeholder(
        self, target: "Target", args: tuple[Argument], kwargs: dict[str, Any]
    ) -> Any:
        meta = self.current_node.meta["val"]
        if isinstance(meta, torch.SymInt):
            self.cont_flag_input.append(True)
            return "k.intref()"
        is_contiguous = meta.is_contiguous()
        shape, stride = meta.shape, meta.stride()
        is_symbolic = any(isinstance(s, torch.SymInt) and s.node.is_symbolic() for s in shape)
        need_trans = not is_contiguous and (not self.use_view or (not is_symbolic and(stride[-1] != 1 or shape[-1] == 1)))
        self.cont_flag_input.append(not need_trans)

        def _to_int_array(sym_arr):
            if is_symbolic:
                return [-1] * len(sym_arr)
            else:
                return [int(s) for s in sym_arr]
        if is_contiguous or need_trans:
            return f"k.load({_to_int_array(shape)}, {meta.dtype})"
        else:
            return f"k.view_load({_to_int_array(shape)}, {_to_int_array(stride)}, {meta.dtype})"

    def call_function(
        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        if target not in DVM_OP_REGISTRY:
            raise NotImplementedError(f"{target} not implemented in DVM")
        return DVM_OP_REGISTRY[target](*args, **kwargs)

    def output(
        self, target: "Target", args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        outs = super().output(target, args, kwargs)

        def codegen(out, node: torch.fx.Node):
            return f"k.store({out}, {node.meta['val'].dtype})"

        return pytree.tree_map(codegen, outs, tuple(self.current_node.all_input_nodes))


class TestOpSupport(OperatorSupportBase):
    def __init__(self, contiguous_only=False):
        super().__init__()
        self.contiguous_only = contiguous_only

    def check_input(self, node: torch.fx.Node):
        input_dtypes = []

        for input_node in node.all_input_nodes:
            if not isinstance(input_node, torch.fx.Node):
                continue
            val = input_node.meta["val"]
            if not isinstance(val, torch.Tensor):
                return False
            if self.contiguous_only and not val.is_contiguous():
                return False
            input_dtypes.append(val.dtype)

        if len(input_dtypes) > 0:
            first_dtype = input_dtypes[0]
            if first_dtype not in DVM_SUPPORT_TYPE:
                return False
            return all(dtype == first_dtype for dtype in input_dtypes)

        return True

    def is_node_supported(self, submodules, node):
        if node.op == "call_function" and node.target in DVM_OP_REGISTRY:
            return self.check_input(node)
        return False

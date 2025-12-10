from typing import Any, Optional


import torch
import torch.utils._pytree as pytree
from torch.fx.node import Argument, Target
from torch.fx.passes.operator_support import OperatorSupportBase
from torch._inductor.utils import IndentedBuffer
from .op_emitter import DVM_OP_REGISTRY

aten = torch.ops.aten

DVM_SUPPORT_TYPE = [
    torch.bfloat16,
    torch.float16,
    torch.bool,
    torch.float32,
    torch.int32,
]


def _is_last2_transpose_tensor(t: torch._subclasses.FakeTensor) -> bool:
    if t.dim() < 2:
        return False

    if not (t.stride(-2) == 1 and t.stride(-1) == t.size(-2)):
        return False

    batch = t.size(-1) * t.size(-2)
    for d in range(t.dim() - 3, -1, -1):
        if t.stride(d) != batch:
            return False
        batch *= t.size(d)

    return True


def _is_support_mm(node: torch.fx.Node) -> bool:
    UINT16_MAX = (1 << 16) - 1
    UINT8_MAX = (1 << 8) - 1
    MAX_INNER = UINT16_MAX - UINT8_MAX

    def inner_axis_length(t: torch._subclasses.FakeTensor):
        if _is_last2_transpose_tensor(t):
            return t.mT.size(-1)
        return t.size(-1)

    def check(input_node):
        t = input_node.meta["val"]
        inner_axis = inner_axis_length(t)
        if isinstance(inner_axis, torch.SymInt):
            return False
        if t.dim() > 4 or inner_axis > MAX_INNER:
            return False
        return True

    if node.target in [aten.mm.default, aten.bmm.default]:
        lhs = node.args[0]
        rhs = node.args[1]
    elif node.target is aten.addmm.default:
        lhs = node.args[1]
        rhs = node.args[2]
    else:
        return False
    if node.meta['val'].dtype not in (torch.float16, torch.bfloat16):
        return False
    
    return check(lhs) and check(rhs)

def annotate_mm_transpose_flags(gm: torch.fx.GraphModule):
    flag = False
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        if node.target in [aten.mm.default, aten.bmm.default]:
            lhs = node.args[0]
            rhs = node.args[1]
            flag = True
        elif node.target is aten.addmm.default:
            add = node.args[0]
            lhs = node.args[1]
            rhs = node.args[2]
            if add.meta['val'].dim() == 1 and node.kwargs.get('beta', 1) == 1 and node.kwargs.get('alpha', 1) == 1:
                node.meta["use_bias"] = True
            flag = True
        else:
            continue
        node.meta["transA"] = False
        node.meta["transB"] = False
        if lhs.op == "placeholder" and _is_last2_transpose_tensor(lhs.meta["val"]):
            node.meta["transA"] = True
            lhs.meta["trans"] = True
        if rhs.op == "placeholder" and _is_last2_transpose_tensor(rhs.meta["val"]):
            node.meta["transB"] = True
            rhs.meta["trans"] = True

    return flag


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
        self.is_mix_kernel = annotate_mm_transpose_flags(gm)
        if not outside_kernel:
            if dynamic:
                if self.is_mix_kernel:
                    self.code.splice("k = DynKernel(KernelType.kDynMixShape)")
                else:
                    self.code.splice("k = DynKernel(KernelType.kDynShape)")
            else:
                if self.is_mix_kernel:
                    self.code.splice(
                        "k = Kernel(KernelType.kStaticMix)")
                else:
                    self.code.splice("k = Kernel(KernelType.kStaticShape)")
        self.current_node = None
        self.cont_flag_input = []
        self.need_trans_input = []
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
        elif isinstance(meta, torch.SymFloat):
            self.cont_flag_input.append(True)
            return "k.floatref()"

        assert isinstance(val, torch._subclasses.FakeTensor)
        is_contiguous = val.is_contiguous()
        shape, stride, dtype = val.shape, val.stride(), val.dtype
        is_symbolic = any(isinstance(s, torch.SymInt)
                          and s.node.is_symbolic() for s in shape)
        need_trans = (
            not is_contiguous
            and (
                not self.use_view
                or (not is_symbolic and (stride[-1] != 1 or shape[-1] == 1))
            )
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
        meta = self.current_node.meta

        if target in [aten.mm.default, aten.bmm.default]:
            args = (*args, meta.get("transA", False),
                    meta.get("transB", False))
        elif target in [aten.addmm.default]:
            args = (*args, meta.get("transA", False),
                    meta.get("transB", False), meta.get("use_bias", False))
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
        # Todo OP_RULE
        return _is_support_mm(node)

    def is_node_supported(self, submodules, node):
        if node.op == "call_function" and node.target in DVM_OP_REGISTRY:
            return self.check_input(node)
        return False

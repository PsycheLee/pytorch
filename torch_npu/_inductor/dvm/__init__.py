from functools import wraps, partial
import sys
import torch

import torch_npu
from torch_npu._C.dvm import (
    GraphSplitKernel,
    Kernel,
    NDObject,
    DynGraphSplitKernel,
    KernelType,
    KernelFlag,
    DynKernel,
)

debug_mode = False


def promote_bf16(fn):
    @wraps(fn)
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


unsupported_bf16_ops = [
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


_FLAG_DYNAMIC = KernelFlag.kDynamic.value
_FLAG_UNIFY_WS = KernelFlag.kUnifyWS.value
_FLAG_SPECULATE = KernelFlag.kSpeculate.value

KERNEL_FACTORY = {
    ("mix", True): partial(DynKernel, KernelType.kMix, _FLAG_DYNAMIC),
    ("mix", False): partial(Kernel, KernelType.kMix, 0),
    ("split", True): DynGraphSplitKernel,
    ("split", False): GraphSplitKernel,
    ("spec", True): partial(
        DynKernel, KernelType.kVector, _FLAG_DYNAMIC | _FLAG_SPECULATE
    ),
    ("spec", False): partial(Kernel, KernelType.kVector, _FLAG_SPECULATE),
    ("vector", True): partial(DynKernel, KernelType.kVector, _FLAG_DYNAMIC),
    ("vector", False): partial(Kernel, KernelType.kVector, 0),
}


def kernel(
    ktype: str = "split",
    dyn_shape: bool = False,
):
    """
    Kernel decorator factory.

    The decorated function `builder(kobj)` is responsible for constructing
    the kernel object (IR / graph / configuration).

    The returned object `fn` supports:
      - fn(*args, **kwargs)
      - fn.run(*args, **kwargs)   # exactly the same as fn(*args, **kwargs)

    Additional attributes:
      - fn.kobj       : the underlying kernel object
    """

    def decorate(builder):
        kobj = KERNEL_FACTORY[(ktype, dyn_shape)]()
        kernel_name = getattr(builder, "__name__", "<unknown>")

        builder(kobj)
        kobj.setup()

        def _format_args(args):
            dump_parts = []
            arg_summaries = []
            for a in args:
                if isinstance(a, torch.Tensor):
                    shape = tuple(a.shape)
                    dump_parts.append(str(a.shape))
                    arg_summaries.append(
                        f"Tensor(shape={shape}, dtype={a.dtype}, device={a.device})"
                    )
                elif isinstance(a, torch.SymInt):
                    name = type(a).__name__
                    dump_parts.append(name)
                    arg_summaries.append(name)
                elif isinstance(a, torch.SymFloat):
                    name = type(a).__name__
                    dump_parts.append(name)
                    arg_summaries.append(name)
                else:
                    arg_summaries.append(type(a).__name__)
            return dump_parts, arg_summaries

        def _post_run(args):
            try:
                torch_npu.npu.synchronize()
            except Exception as exc:
                dump_text = kobj.dump()
                das_text = kobj.das()
                dump_parts, arg_summaries = _format_args(args)
                dump_id = ",".join(dump_parts)
                msg = [
                    "DVM debug sync failed.",
                    f"kernel_name={kernel_name}",
                    f"dump_id={dump_id}",
                    f"args={arg_summaries}",
                    f"dump={dump_text}",
                    f"das={das_text}",
                    f"error={type(exc).__name__}: {exc}",
                ]
                print("\n".join(msg), file=sys.stderr)
                raise

        @wraps(builder)
        def fn(*args, **kwargs):
            r"""fn(*args, **kwargs) -> Tensor

            Execute the built DVM kernel with input tensors only.

            Args:
                *args (Tensor): input tensors.
                **kwargs: unused.

            Returns:
                Tensor: output tensor(s).

            Examples::
                >>> out = fn(x)
            """
            outputs = kobj(*args)
            if debug_mode:
                _post_run(args)
            return outputs

        def run(*args, **kwargs):
            r"""run(*args, **kwargs) -> None

            Execute the built DVM kernel with input and output tensors.

            Args:
                *args (Tensor): input and output tensors. Output tensors are
                  provided as pre-allocated buffers.
                **kwargs: unused.

            Returns:
                None

            Examples::
                >>> run(x, out)
            """
            kobj(*args)
            if debug_mode:
                _post_run(args)

        fn.run = run
        fn.kobj = kobj

        return fn

    return decorate


for name in unsupported_bf16_ops:
    fn = getattr(Kernel, name, None)
    if fn is not None:
        wrapped = promote_bf16(fn)
        setattr(Kernel, name, wrapped)

Kernel.set_deterministic(torch.are_deterministic_algorithms_enabled())

import torch
from functools import wraps, partial
from torch_npu._C import (
    GraphSplitKernel,
    Kernel,
    NDObject,
    DynGraphSplitKernel,
    KernelType,
    DynKernel,
    kStaticMix,
    kDynMix,
)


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

for name in unsupported_bf16_ops:
    if hasattr(Kernel, name):
        setattr(Kernel, name, promote_bf16(getattr(Kernel, name)))


class KernelKind:
    MIX = 0
    SPLIT = 1
    VECTOR = 2


KERNEL_FACTORY = {
    (KernelKind.MIX, True): partial(DynKernel, KernelType.kStaticMix),
    (KernelKind.MIX, False): partial(Kernel, KernelType.kDynMix),
    (KernelKind.SPLIT, True): DynGraphSplitKernel,
    (KernelKind.SPLIT, False): GraphSplitKernel,
    (KernelKind.VECTOR, True): partial(DynKernel, KernelType.kDynShape),
    (KernelKind.VECTOR, False): partial(Kernel, KernelType.kStaticShape),
}


def create_kernel(
    ktype: KernelKind = KernelKind.SPLIT,
    dyn_shape: bool = False,
):
    factory = KERNEL_FACTORY[(ktype, dyn_shape)]
    return factory()


def kernel(
    ktype: KernelKind = KernelKind.SPLIT,
    dyn_shape: bool = False,
    dump_to_file="",
    kernel_meta=None,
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
      - fn._dump_set  : internal set for dump de-duplication
    """

    def decorate(builder):
        # 1) Create kernel object
        kobj = create_kernel(ktype, dyn_shape)

        # 2) Let the builder populate the kernel object
        builder(kobj)

        # 3) Finalize kernel construction
        kobj.setup()

        # 4) Apply metadata and optional codegen
        #    (equivalent to the old DvmCompilerKernel behavior)
        if kernel_meta is not None:
            kobj.set_kernel_info(
                kernel_meta.get("kernel_name"),
                kernel_meta.get("kernel_fullname"),
                kernel_meta.get("contiguity_flags"),
            )

        # 5) Build the callable wrapper

        @wraps(builder)
        def fn(*args, **kwargs):
            outputs = kobj(*args, **kwargs)

            # Optional dumping with shape-based de-duplication
            if dump_to_file:
                dims = []
                for a in args:
                    if hasattr(a, "shape"):
                        dims.append("_".join(str(d) for d in a.shape))
                    else:
                        dims.append(type(a).__name__)
                dump_id = ",".join(dims)

                if dump_id not in fn._dump_set:
                    fn._dump_set.add(dump_id)
                    with open(dump_to_file, "a") as fd:
                        fd.write(kobj.dump())
                        fd.write("\n")
                        fd.write(kobj.das())
                        fd.write("\n")

            return outputs

        # 6) Expose execution aliases and internal state
        fn.run = fn  # `run` is an alias of `__call__`
        fn.kobj = kobj  # expose the underlying kernel object
        fn._dump_set = set()  # dump de-duplication set

        return fn

    return decorate

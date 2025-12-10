import torch
from functools import wraps
from torch_npu._C import GraphSplitKernel, Kernel, NDObject, DynGraphSplitKernel, KernelType, DynKernel, kStaticMix, kDynMix


def promote_type(fn):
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
        
        
def kernel(dyn_shape=False, ktype="split", dump_to_file=""):
    if callable(dyn_shape):
        kobj = GraphSplitKernel(False)
        dyn_shape(kobj)
        kobj.setup()
        return kobj
    kobj = DynGraphSplitKernel() if dyn_shape else GraphSplitKernel()
    def decorate(func):
        func(kobj)
        kobj.setup()
        if not dump_to_file:
            return kobj
        @wraps(func)
        def dumper(*args, **kwargs):
            outputs = kobj(*args, **kwargs)
            dims = []
            for a in args:
                dims.append("_".join(str(d) for d in a.shape))
            dump_id = ",".join(dims)
            if dump_id not in dumper._dump_set:
                dumper._dump_set.add(dump_id)
                with open(dump_to_file, "a") as fd:
                    fd.write(kobj.dump())
                    fd.write("\n")
                    fd.write(kobj.das())
                    fd.write("\n")
            return outputs
        dumper._dump_set = set()
        return dumper
    return decorate

from functools import wraps
from torch_npu._C import GraphSplitKernel

def kernel(dyn_shape=False, ktype="split", dump_to_file=""):
    if callable(dyn_shape):
        kobj = GraphSplitKernel(False)
        dyn_shape(kobj)
        kobj.setup()
        return kobj
    kobj = GraphSplitKernel(dyn_shape) # TODO: other ktype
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

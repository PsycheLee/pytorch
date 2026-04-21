from functools import wraps
import torch
from torch_npu.utils._error_code import ErrCode, pta_error


def export_public_ops(globals_dict, public_npu_functions, all_list):
    def _wrap_torch_error_func(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            raise RuntimeError(
                f"torch.{func.__name__} is deprecated and will be removed in future version. "
                f"Use torch_npu.{func.__name__} instead." + pta_error(ErrCode.NOT_SUPPORT)
            )
        return wrapper

    for name in dir(torch.ops.npu):
        if name.startswith("__") or name in ["_dir", "name"]:
            continue
        globals_dict[name] = getattr(torch.ops.npu, name)
        if name in public_npu_functions and name not in all_list:
            all_list.append(name)
        setattr(torch, name, _wrap_torch_error_func(getattr(torch.ops.npu, name)))


def export_dtype_symbols():
    import torch_npu

    for name in dir(torch_npu._C._cd.DType):
        if name.startswith("__") or name in ["_dir", "name"]:
            continue
        setattr(torch_npu, name, getattr(torch_npu._C._cd.DType, name))

__all__ = []

from typing import List

import torch_npu
from torch_npu.utils._error_code import ErrCode, pta_error


def _set_thread_affinity(core_range: List[int] | List[List[int]] | None = None):
    if core_range is None:
        torch_npu._C._npu_set_thread_affinity(-1, -1)
    elif len(core_range) == 2 and type(core_range[0]) is int and type(core_range[1]) is int and core_range[0] >= 0 and core_range[1] >= 0:
        torch_npu._C._npu_set_thread_affinity(core_range[0], core_range[1])
    elif type(core_range[0]) is list:
        is_valid = True
        for i in range(len(core_range)):
            if not (len(core_range[i]) == 2 and type(core_range[i][0]) is int and type(core_range[i][1]) is int and core_range[i][0] >= 0 and core_range[i][1] >= 0):
                is_valid = False
                break
        if is_valid:
            core_list = []
            for i in range(len(core_range)):
                for j in range(core_range[i][0], core_range[i][1] + 1):
                    core_list.append(j)
            torch_npu._C._npu_set_thread_affinity(core_list)
    else:
        raise ValueError(f"Invalid core range: {core_range}." + pta_error(ErrCode.PARAM))


def _reset_thread_affinity():
    torch_npu._C._npu_reset_thread_affinity()
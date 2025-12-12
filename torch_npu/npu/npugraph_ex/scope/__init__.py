__all__ = [
    "npu_wait_tensor",
    "npu_stream_switch",
    "limit_core_num",
]

import torch


def npu_wait_tensor(self: torch.Tensor, dependency: torch.Tensor):
    import torchair
    return torchair.scope.npu_wait_tensor(self, dependency)


def npu_stream_switch(stream_tag: str):
    import torchair
    return torchair.scope.npu_stream_switch(stream_tag, 0)


def super_kernel(scope: str, options: str = ''):
    import torchair
    return torchair.scope.super_kernel(scope, options)


def limit_core_num(op_aicore_num: int, op_vectorcore_num: int):
    import torchair
    return torchair.scope.limit_core_num(op_aicore_num, op_vectorcore_num)
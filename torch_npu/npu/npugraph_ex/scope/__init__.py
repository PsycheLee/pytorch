__all__ = [
    "npu_wait_tensor",
    "npu_stream_switch",
    "super_kernel",
    "limit_core_num",
]

import torch
import torchair


def npu_wait_tensor(self: torch.Tensor, dependency: torch.Tensor):
    return torchair.scope.npu_wait_tensor(self, dependency)


def npu_stream_switch(stream_tag: str):
    return torchair.scope.npu_stream_switch(stream_tag, 0)


def super_kernel(scope: str, options: str = ''):
    return torchair.scope.super_kernel(scope, options)


def limit_core_num(op_aicore_num: int, op_vectorcore_num: int):
    return torchair.scope.limit_core_num(op_aicore_num, op_vectorcore_num)
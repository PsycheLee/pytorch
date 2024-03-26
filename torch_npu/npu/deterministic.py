import torch

from torch import Tensor
from torch.autograd.function import Function
from torch._subclasses.fake_tensor import FakeTensor
from torch_npu.utils.error_code import ErrCode, pta_error


class DeterAlgorithmsBenginOp(Function):

    @staticmethod
    def forward(ctx, tensor):
        if isinstance(tensor, FakeTensor):
            raise NotImplementedError(
                "torch.npu.enable_deterministic_algorithms do not support to graph." + pta_error(ErrCode.NOT_SUPPORT))
        else:
            with torch.autograd.profiler.record_function("deterAlgorithms_benginop_forward"):
                torch.use_deterministic_algorithms(True)
        return tensor

    @staticmethod
    def backward(ctx, grad_outputs):
        if isinstance(grad_outputs, FakeTensor):
            raise NotImplementedError(
                "torch.npu.enable_deterministic_algorithms do not support to graph." + pta_error(ErrCode.NOT_SUPPORT))
        else:
            with torch.autograd.profiler.record_function("deterAlgorithms_benginop_backward"):
                torch.use_deterministic_algorithms(False)
        return grad_outputs


class DeterAlgorithmsEndOp(Function):
    @staticmethod
    def forward(ctx, tensor):
        if isinstance(tensor, FakeTensor):
            raise NotImplementedError(
                "torch.npu.disable_deterministic_algorithms do not support to graph." + pta_error(ErrCode.NOT_SUPPORT))
        else:
            with torch.autograd.profiler.record_function("deterAlgorithms_endop_forward"):
                torch.use_deterministic_algorithms(False)
        return tensor

    @staticmethod
    def backward(ctx, grad_outputs):
        if isinstance(grad_outputs, FakeTensor):
            raise NotImplementedError(
                "torch.npu.disable_deterministic_algorithms do not support to graph." + pta_error(ErrCode.NOT_SUPPORT))
        else:
            with torch.autograd.profiler.record_function("deterAlgorithms_endop_backward"):
                torch.use_deterministic_algorithms(True)
        return grad_outputs


def enable_deterministic_algorithms(tensor: Tensor):
    return DeterAlgorithmsBenginOp.apply(tensor)


def disable_deterministic_algorithms(tensor: Tensor):
    return DeterAlgorithmsEndOp.apply(tensor)

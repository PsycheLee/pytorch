import torch
from torch_npu._internal._init_state import mark_privateuse1_backend_registered


def register_privateuse1_backend():
    import torch_npu

    torch.utils.rename_privateuse1_backend("npu")
    torch._register_device_module("npu", torch_npu.npu)
    unsupported_dtype = [torch.quint8, torch.quint4x2, torch.quint2x4, torch.qint32, torch.qint8]
    torch.utils.generate_methods_for_privateuse1_backend(
        for_tensor=True,
        for_module=True,
        for_storage=True,
        unsupported_dtype=unsupported_dtype
    )
    torch.nn.parameter.UninitializedTensorMixin._allowed_methods.append(torch.Tensor.npu)

    mark_privateuse1_backend_registered()
